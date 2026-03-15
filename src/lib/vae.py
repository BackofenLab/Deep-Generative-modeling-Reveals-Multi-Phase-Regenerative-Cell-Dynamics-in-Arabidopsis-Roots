from lib.clrloss import HardConLoss, iMIXConLoss, generate_pairsimi_cosine, generate_mix_params, mixup_data

import torch
import torch.nn as nn
import torch.nn.functional as F

import umap
from sklearn.manifold import TSNE

from hyperspherical_vae.distributions import VonMisesFisher, HypersphericalUniform

class Encoder(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_layers, distribution="normal"):
        super(Encoder, self).__init__()
        self.z_dim = output_dim
        
        layers = []
        current_dim = input_dim

        for h_dim in hidden_layers:
            layers.append(nn.Linear(current_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.LeakyReLU())
            current_dim = h_dim

        self.network = nn.Sequential(*layers)
        
        self.distribution = distribution
        self.z_mu = nn.Linear(hidden_layers[-1], self.z_dim)

        if self.distribution == 'normal':
            self.z_var = nn.Linear(hidden_layers[-1], self.z_dim)
        elif self.distribution == 'vmf':
            self.z_var = nn.Linear(hidden_layers[-1], 1)
        else:
            raise NotImplemented

        
    def forward(self, x):
        h = self.network(x)

        if self.distribution == "normal":
            z_mu = self.z_mu(h)
            z_var = F.softplus(self.z_var(h))
            z_var = torch.clamp(z_var, min=1e-10, max=1e10)
        elif self.distribution == "vmf":
            z_mu = self.z_mu(h)
            z_mu = z_mu / z_mu.norm(dim=-1, keepdim=True)
            #z_mu = F.normalize(z_mu, p=2, dim=-1)

            z_var = F.softplus(self.z_var(h)) + 1
        else:
            raise NotImplemented
        
        return z_mu, z_var


class Decoder(nn.Module):
    def __init__(self, z_dim, output_dim, hidden_layers, obs_dist="nb"):
        super(Decoder, self).__init__()
        self.obs_dist = obs_dist
        
        layers = []
        input_dim = z_dim
        for h_dim in hidden_layers:
            layers.append(nn.Linear(input_dim, h_dim))
            layers.append(nn.LeakyReLU())
            input_dim = h_dim

        self.network = nn.Sequential(*layers)
        self.fc_mu = nn.Linear(input_dim, output_dim)
        
        if obs_dist in ["nb", "zinb"]:
            self.fc_sigma = nn.Linear(input_dim, output_dim)

        if obs_dist == "zinb":
            self.fc_pi = nn.Linear(input_dim, output_dim)


    def forward(self, z):
        h = self.network(z)

        mu = self.fc_mu(h)
        if self.obs_dist == "bce":
            # BCE expects data between 0 and 1
            mu = F.sigmoid(mu)
        else:
            mu = F.softplus(mu)
        
        if self.obs_dist == "nb":
            sigma = self.fc_sigma(h)
            sigma = F.softplus(sigma) 
            sigma = torch.clamp(sigma, min=1e-10, max=1e10)
            
            return (mu, sigma)
        elif self.obs_dist == "zinb":
            sigma = self.fc_sigma(h)
            sigma = F.softplus(sigma) 
            sigma = torch.clamp(sigma, min=1e-10, max=1e10)

            pi = self.fc_pi(h)
            pi = F.sigmoid(pi)
            
            return (mu, sigma, pi)
        else: 
            return mu

def log_likelihood_nb(x, mu, sigma, eps=1e-16):
    log_mu_sigma = torch.log(mu + sigma + eps)

    # Log Likelihood terms
    ll = torch.lgamma(x + sigma) \
        - torch.lgamma(sigma) \
        - torch.lgamma(x + 1) \
        + sigma * torch.log(sigma + eps) \
        - sigma * log_mu_sigma \
        + x * torch.log(mu + eps) \
        - x * log_mu_sigma \

    return ll

def log_likelihood_zinb(x, mu, sigma, pi, eps=1e-16):
    ll_nb = log_likelihood_nb(x, mu, sigma, eps)

    # For y > 0, include the extra log(1-pi)
    nb_case = torch.log(1 - pi + eps) + ll_nb

    # For y = 0, NB probability (of zero counts) is: (theta/(theta+y_pred))^theta
    # so the log-probability is log(pi + (1-pi)*((theta/(theta+y_pred))^theta))
    zero_case = torch.log(pi + (1 - pi) * torch.pow(sigma / (sigma + mu + eps), sigma) + eps)
    
    # Use y==0 when y_true is (approximately) 0.
    ll = torch.where(mu < eps, zero_case, nb_case)
    
    return ll

class VAE(nn.Module):
    def __init__(self, input_dim, z_dim, encoder_layers, decoder_layers, distribution="normal", obs_dist="nb", pairsimi_threshold=0.5, beta_dist_alpha=1.0, temperature=0.05):
        super(VAE, self).__init__()
        self.z_dim, self.beta_dist_alpha, self.pairsimi_threshold, self.distribution = z_dim, beta_dist_alpha, pairsimi_threshold, distribution
        self.encoder = Encoder(input_dim, z_dim, encoder_layers, distribution)
        self.decoder = Decoder(z_dim, input_dim, decoder_layers, obs_dist=obs_dist)
    
        self.hcl = HardConLoss(temperature=temperature)
        self.mcl = iMIXConLoss(temperature=temperature)
        self.obs_dist = obs_dist
    
        if distribution not in ["normal", "vmf"]:
            raise NotImplemented
            
        if obs_dist not in ["nb", "zinb", "bce", "ce", "mse"]:
            raise NotImplemented

    def forward(self, x):
        z_mu, z_var = self.encoder(x)
        q_z, p_z = self.reparametrize(z_mu, z_var)
        z = q_z.rsample()

        decoder_output = self.decoder(z)

        return z_mu, z_var, q_z, p_z, decoder_output

    def loss(self, x, annealing_beta=1, give_components=False):
        z_mu, z_var, q_z, p_z, decoder_output = self.forward(x) # Decoder now outputs distribution parameters

        if self.distribution == 'normal':
            kl_loss = torch.distributions.kl.kl_divergence(q_z, p_z).sum(dim=-1).mean()
        elif self.distribution == 'vmf':
            kl_loss = torch.distributions.kl.kl_divergence(q_z, p_z).mean()

        if self.obs_dist == "nb":
            mu, sigma = decoder_output
            recons = -log_likelihood_nb(x, mu, sigma).sum(dim=-1).mean()
        if self.obs_dist == "zinb":
            mu, sigma, pi = decoder_output
            recons = -log_likelihood_zinb(x, mu, sigma, pi).sum(dim=-1).mean()
        elif self.obs_dist == "bce":
            mu = decoder_output
            recons = nn.BCELoss(reduction='none')(mu, x).sum(dim=-1).mean()
        elif self.obs_dist == "ce":
            mu = decoder_output
            recons = nn.CrossEntropyLoss(reduction='none')(mu, x).sum(dim=-1).mean()
        elif self.obs_dist == "mse":
            mu = decoder_output
            recons = nn.MSELoss(reduction='none')(mu, x).sum(dim=-1).mean()
        
        loss = recons + annealing_beta * kl_loss

        if not give_components:
            return loss
        return loss, recons, kl_loss

    def hc_loss(self, x):
        z_mu, z_var = self.encoder(x)
        q_z, _ = self.reparametrize(z_mu, z_var)
                        
        # Add noise to X and pass it through the encoder again
        x_perturbed = x + torch.randn_like(x) * 0.1

        z_mu_2, z_var_2 = self.encoder(x_perturbed)
        q_z_2, _ = self.reparametrize(z_mu_2, z_var_2)

        feat1 = q_z.rsample() 
        feat2 = q_z_2.rsample()

        feat1 = F.normalize(feat1, p=1, dim=-1)
        feat2 = F.normalize(feat2, p=1, dim=-1)

        pairsimi = generate_pairsimi_cosine(x, x_perturbed, threshold=self.pairsimi_threshold)
        
        return self.hcl(feat1, feat2, pairsimi)["instdisc_loss"]
        
    def imix_loss(self, x):
        z_mu, z_var = self.encoder(x)
        q_z, _ = self.reparametrize(z_mu, z_var)
        
        feat1 = q_z.rsample()

        # mix X
        mix_rand_list, mix_lambda = generate_mix_params(feat1.shape[0], alpha=self.beta_dist_alpha)

        x_perturbed = mixup_data(x, mix_rand_list, mix_lambda)
          
        z_mu_2, z_var_2 = self.encoder(x_perturbed)
        q_z_2, _ = self.reparametrize(z_mu_2, z_var_2)
        
        feat2 = q_z_2.rsample()

        feat1 = F.normalize(feat1, p=2, dim=-1)
        feat2 = F.normalize(feat2, p=2, dim=-1)
        
        return self.mcl(feat1, feat1, mix_rand_list, mix_lambda)["instdisc_loss"]

    def reparametrize(self, z_mu, z_var):
        if self.distribution == 'normal':
            q_z = torch.distributions.normal.Normal(z_mu, z_var)
            p_z = torch.distributions.normal.Normal(
                torch.zeros_like(z_mu, device=z_mu.device),
                torch.ones_like(z_var, device=z_var.device)
            )
        elif self.distribution == 'vmf':
            q_z = VonMisesFisher(z_mu, z_var)
            p_z = HypersphericalUniform(self.z_dim - 1, device=z_mu.device)
        else:
            raise NotImplementedError

        return q_z, p_z
        
    def apply_umap(self, x, n_components=2, n_neighbors=15, min_dist=0.1, metric='euclidean', spread=1.0, reducer=None, random_state=None):
        z_mu, z_var = self.encoder(x)
        q_z, _ = self.reparametrize(z_mu, z_var)
        
        z_latent = q_z.rsample().detach().cpu().numpy()
    
        if reducer is None:
            reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist,
                                metric=metric, spread=spread, random_state=random_state)
            z_umap = reducer.fit_transform(z_latent)
    
            return z_umap, z_latent, reducer        
    
        z_umap = reducer.transform(z_latent)
            
        return z_umap, z_latent, None

    def apply_tsne(self, x, n_components=2, perplexity=30.0, learning_rate=200.0, random_state=None):
        z_mu, z_var = self.encoder(x)
        q_z, _ = self.reparametrize(z_mu, z_var)
        
        z_latent = q_z.rsample().detach().cpu().numpy()
        
        reducer = TSNE(n_components=n_components, perplexity=perplexity, learning_rate=learning_rate, random_state=random_state)
        z_tsne = reducer.fit_transform(z_latent)
        
        return z_tsne, z_latent
    
    
def apply_tsne_z(z_latent, n_components=2, perplexity=30.0, learning_rate=200.0):
    z_latent = z_latent.detach().cpu().numpy()
        
    reducer = TSNE(n_components=n_components, perplexity=perplexity, learning_rate=learning_rate)
    z_tsne = reducer.fit_transform(z_latent)
    return z_tsne


    
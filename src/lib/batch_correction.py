import scanpy as sc
import pandas as pd
import numpy as np

import scgen
import anndata

import scanpy.external as sce


class BatchCorrector:
    def __init__(self, ctr_expr: dict, cut_expr: dict):
        self.ctridents = ctr_expr.keys()
        self.cutidents = cut_expr.keys()
        self.ctr_expr_original = ctr_expr
        self.cut_expr_original = cut_expr

        # Convert data into adata with batches
        self.adata = anndata.AnnData()

        batch = 0
        for ident in self.ctridents:
            adata_tmp = anndata.AnnData(ctr_expr[ident])
            adata_tmp.obs['batch'] = str(batch) # Use string to be consistent with scanpy combat
            self.adata = anndata.concat([self.adata, adata_tmp], merge="same")
            batch += 1

        for ident in self.cutidents:
            adata_tmp = anndata.AnnData(cut_expr[ident])
            adata_tmp.obs['batch'] = str(batch) # Use string to be consistent with scanpy combat
            self.adata = anndata.concat([self.adata, adata_tmp], merge="same")
            batch += 1

    def apply(self, mode = "combat"):
        if mode not in ["combat", "scgen"]:
            raise NotImplementedError(f"Mode '{mode}' is not implemented. Choose from 'combat', 'scgen', 'harmony'.")

        adata_corrected = self.adata.copy()
        if mode == "combat":
            sc.pp.combat(adata_corrected, key="batch", inplace=True)

        elif mode == "scgen":
            gen = scgen.SCGEN(adata_corrected)
            adata_corrected = gen.batch_removal()


        ctr_expr_corrected = {}
        cut_expr_corrected = {}

        batch_count = 0
        for ident in self.ctridents:
            adata_batch = adata_corrected[adata_corrected.obs['batch'] == str(batch_count)]
            ctr_expr_corrected[ident] = pd.DataFrame(adata_batch.X, columns=adata_batch.var_names, index=adata_batch.obs_names)
            batch_count += 1

        for ident in self.cutidents:
            adata_batch = adata_corrected[adata_corrected.obs['batch'] == str(batch_count)]
            cut_expr_corrected[ident] = pd.DataFrame(adata_batch.X, columns=adata_batch.var_names, index=adata_batch.obs_names)
            batch_count += 1

        return ctr_expr_corrected, cut_expr_corrected
    
def apply_harmony(z_latent: np.ndarray, joint_batches):
    adata = anndata.AnnData(z_latent)
    adata.obsm['X_pca'] = z_latent
    adata.obs['batch'] = pd.Categorical(joint_batches)
    sce.pp.harmony_integrate(adata, 'batch')
    z_latent_new = adata.obsm['X_pca_harmony']
    return z_latent_new

def apply_pca_harmony(x: np.ndarray, joint_batches):
    adata = anndata.AnnData(x)
    sc.pp.pca(adata)
    adata.obs['batch'] = pd.Categorical(joint_batches)

    sce.pp.harmony_integrate(adata, 'batch')
    z_latent_new = adata.obsm['X_pca_harmony']
    return z_latent_new
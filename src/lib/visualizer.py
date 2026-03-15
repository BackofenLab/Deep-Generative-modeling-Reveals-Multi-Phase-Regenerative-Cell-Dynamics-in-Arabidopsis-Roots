import matplotlib.pyplot as plt
import numpy as np
import matplotlib.cm as cm
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D

def visualize_sidebyside_2d(z_dict: dict[str, np.ndarray], clusters_dict: dict[str, np.ndarray], num_clusters: int, idents: list[str], method: str, figsizex: int = 6, figsizey: int = 12):
    """
    Visualizes clusters_dict[ident] in z_dict[ident] for each ident in idents side by side with shared axes.

    Args:
        z_dict: Dictionary where keys are identifiers (strings) and values are 2D numpy arrays representing the embeddings.
        clusters_dict: Dictionary where keys are identifiers (strings) and values are numpy arrays representing the cluster assignments.
        num_clusters: The number of clusters.
        idents: A list of identifiers (strings) to visualize.
        method: The dimensionality reduction method used (e.g., 'UMAP', 't-SNE').
        val: The type of value being visualized (e.g., 'Labels', 'Conditions').
        legend: The title for the color legend (e.g., 'Cluster', 'Group').
    """
    num_plots = len(idents)
    if num_plots == 0:
        print("No identifiers provided for visualization.")
        return

    _, axes = plt.subplots(1, num_plots, figsize=(figsizex * num_plots, figsizey)) 

    if num_plots == 1:
        axes = [axes]  # Ensure axes is always a list for consistent indexing

    # Define color palettes based on the number of clusters (same logic as visualize_clusters_2d)
    if num_clusters == 2:
        all_colors = ['#D81B60', '#004D40']
    elif num_clusters <= 20:
        all_colors = plt.cm.tab20(np.linspace(0, 1, num_clusters))
    elif num_clusters <= 40:
        colors = plt.cm.tab20(np.linspace(0, 1, 20))
        colorsb = plt.cm.tab20b(np.linspace(0, 1, num_clusters - 20))
        all_colors = np.vstack((colors, colorsb))
    elif num_clusters <= 60:
        colors = plt.cm.tab20(np.linspace(0, 1, 20))
        colorsb = plt.cm.tab20b(np.linspace(0, 1, 20))
        colorsc = plt.cm.tab20c(np.linspace(0, 1, num_clusters - 40))
        all_colors = np.vstack((colors, colorsb, colorsc))
    else:
        colors = plt.cm.tab20(np.linspace(0, 1, 20))
        colorsb = plt.cm.tab20b(np.linspace(0, 1, 20))
        colorsc = plt.cm.tab20c(np.linspace(0, 1, 20))
        rest = plt.cm.viridis(np.linspace(0, 1, num_clusters - 60))
        all_colors = np.vstack((colors, colorsb, colorsc, rest))

    # Determine minimum and maximum x and y values across all plots
    min_x, max_x = float('inf'), float('-inf')
    min_y, max_y = float('inf'), float('-inf')

    for ident in idents:
        z = z_dict[ident]
        min_x = min(min_x, np.min(z[:, 0])) - 0.2
        max_x = max(max_x, np.max(z[:, 0])) + 0.2
        min_y = min(min_y, np.min(z[:, 1])) - 0.2
        max_y = max(max_y, np.max(z[:, 1])) + 0.2

    # Determine minimum cluster value for consistent color mapping
    min_cluster_all = float('inf')
    for ident in idents:
        min_cluster_all = min(min_cluster_all, np.min(clusters_dict[ident]))

    bounds = np.array([-0.5 + min_cluster_all + i for i in range(num_clusters + 1)])  # Boundaries for color intervals
    norm = BoundaryNorm(boundaries=bounds, ncolors=len(all_colors))
    custom_cmap = ListedColormap(all_colors)

    for i, ident in enumerate(idents):
        z = z_dict[ident]
        clusters = clusters_dict[ident]
        ax = axes[i]
        scatter = ax.scatter(z[:, 0], z[:, 1], c=clusters, cmap=custom_cmap, norm=norm, s=5)
        ax.set_title(f'{ident}')
        if i == 0:
            ax.set_ylabel(f'{method} Axis 2')
        else:
            ax.set_yticklabels([])  # Hide y-axis labels
            ax.tick_params(axis='y', left=False)  # Hide y-axis ticks

        ax.set_xlabel(f'{method} Axis 1')
        ax.set_xlim(min_x, max_x)
        ax.set_ylim(min_y, max_y)

    plt.tight_layout()
    plt.show()


def visualize_clusters_2d(
    z: np.ndarray,
    clusters: np.ndarray,
    num_clusters: int = -1,
    method: str = "",
    val: str = "Labels",
    legend: str = "Cluster",
    cluster_names: dict = None
):
    """
    Visualizes clusters in a 2D scatter plot.
    """
    if num_clusters < 2:
        num_clusters = len(np.unique(clusters))
        if num_clusters < 2:
            raise ValueError("Number of clusters must be at least 2.")

    # Define color palettes based on the number of clusters
    if num_clusters == 2:
        all_colors = ['#D81B60', '#004D40']
    elif num_clusters <= 20:
        all_colors = plt.cm.tab20(np.linspace(0, 1, num_clusters))
    elif num_clusters <= 40:
        colors = plt.cm.tab20(np.linspace(0, 1, 20))
        colorsb = plt.cm.tab20b(np.linspace(0, 1, num_clusters - 20))
        all_colors = np.vstack((colors, colorsb))
    elif num_clusters <= 60:
        colors = plt.cm.tab20(np.linspace(0, 1, 20))
        colorsb = plt.cm.tab20b(np.linspace(0, 1, 20))
        colorsc = plt.cm.tab20c(np.linspace(0, 1, num_clusters - 40))
        all_colors = np.vstack((colors, colorsb, colorsc))
    else:
        colors = plt.cm.tab20(np.linspace(0, 1, 20))
        colorsb = plt.cm.tab20b(np.linspace(0, 1, 20))
        colorsc = plt.cm.tab20c(np.linspace(0, 1, 20))
        rest = plt.cm.viridis(np.linspace(0, 1, num_clusters - 60))
        all_colors = np.vstack((colors, colorsb, colorsc, rest))

    minimum_cluster = min(clusters)
    bounds = np.array([-0.5 + minimum_cluster + i for i in range(num_clusters + 1)])  # Boundaries for color intervals
    norm = BoundaryNorm(boundaries=bounds, ncolors=len(all_colors))
    custom_cmap = ListedColormap(all_colors)

    plt.figure(figsize=(10, 8))
    plt.scatter(z[:, 0], z[:, 1], c=clusters, cmap=custom_cmap, norm=norm, s=5)

    # Handle colorbar and legend based on the number of clusters and cluster names
    if num_clusters <= 25:
        tick_locations = np.arange(minimum_cluster, minimum_cluster + num_clusters) # Ticks at cluster centers
        if cluster_names is None:
            plt.colorbar(label=legend, ticks=np.arange(minimum_cluster, minimum_cluster + num_clusters + 1))
        else:
            tick_labels = [cluster_names.get(i, str(i)) for i in tick_locations] # Get names from dict, default to number if not found
            colorbar = plt.colorbar(label=legend, ticks=tick_locations)
            colorbar.ax.set_yticklabels(tick_labels)
    else:
        tick_locations = np.arange(minimum_cluster, minimum_cluster + num_clusters) # Ticks at cluster centers
        if cluster_names is None:
            plt.colorbar(label=legend)
        else:
            tick_labels = [cluster_names.get(i, str(i)) for i in tick_locations] # Get names from dict, default to number if not found
            colorbar = plt.colorbar(label=legend, ticks=tick_locations)
            colorbar.ax.set_yticklabels(tick_labels)

    plt.title(f'{val} in 2D {method} Space')
    plt.xlabel(f'{method} Axis 1')
    plt.ylabel(f'{method} Axis 2')
    plt.show()

def plot_stacked_bar(data: np.ndarray, title: str, sort_by: int = 0):
    """
    Plots a stacked bar chart from topic proportions.
    """
    # Sort columns for better visualization
    sort_columns = (-data[:, 2], -data[:, 1], -data[:, 0]) # Sort by Topic 3, then Topic 2, then Topic 1
    sorted_indices = np.lexsort(sort_columns)
    sorted_data = data[sorted_indices]
    x_positions = np.arange(sorted_data.shape[0]) # X-axis positions for bars

    color_map = cm.get_cmap('tab20', sorted_data.shape[1])
    colors = color_map.colors[:sorted_data.shape[1]]

    # Reorder colors and labels if sorting by a specific topic
    topic_order = np.arange(data.shape[1])
    if 0 < sort_by < data.shape[1]:
        topic_order[[0, sort_by]] = topic_order[[sort_by, 0]]
        colors[[0, sort_by]] = colors[[sort_by, 0]]

    fig, ax = plt.subplots(figsize=(16, 8))
    ax.stackplot(
        x_positions,
        sorted_data.T,
        labels=[f'Topic {i+1}' for i in topic_order],
        colors=colors
    )

    ax.set_title(title)
    ax.set_xlabel('Cells')
    ax.set_ylabel('Topic Proportion')
    ax.legend(loc='upper right', bbox_to_anchor=(1.15, 1))


def plot_stacked_bars(data_dict: dict, idents: list):
    """
    Plots multiple stacked bar charts side-by-side as subplots.
    """
    num_plots = len(data_dict.keys())
    fig, axes = plt.subplots(1, num_plots, figsize=(12, 4)) # Create subplots

    for i, ident in enumerate(idents):
        data = data_dict[ident]
        sorted_indices = np.lexsort((-data[:, 2], -data[:, 1], -data[:, 0])) # Sort data
        sorted_data = data[sorted_indices]
        x_positions = np.arange(sorted_data.shape[0]) # X-axis positions

        color_map = cm.get_cmap('tab20', sorted_data.shape[1])
        colors = color_map.colors[:sorted_data.shape[1]]

        axes[i].stackplot(x_positions, sorted_data.T, colors=colors) # Create stacked bar plot

        axes[i].set_title(ident)
        axes[i].set_xlabel('Cells')
        axes[i].legend(loc='upper right', bbox_to_anchor=(1.15, 1))

    plt.show()


def compare_regenerative(
    vals: np.ndarray,
    preds1: np.ndarray,
    preds2: np.ndarray,
    what: str = "Regenerative Cells",
    method: str = "UMAP",
    pred_type1: str = "Method 1",
    pred_type2: str = "Method 2"
):
    """
    Compares two sets of regenerative cell predictions with 4 colors in a 2D scatter plot.
    """
    # Define colors for prediction combinations:
    # {~preds1 and ~preds2}, {preds1 and ~preds2}, {~preds1 and preds2}, {preds1 and preds2}
    all_colors = ['#D81B60', '#1E88E5', '#FFC107', '#004D40']
    custom_cmap = ListedColormap(all_colors)

    color_indices = (preds2 * 2) + preds1 # Calculate color index for each point

    plt.figure(figsize=(10, 8))

    bounds = np.array([-0.5, 0.5, 1.5, 2.5, 3.5])  # Boundaries for color intervals
    norm = BoundaryNorm(boundaries=bounds, ncolors=len(all_colors))

    # Scatter plot with colors based on prediction combinations
    plt.scatter(vals[:, 0], vals[:, 1], c=color_indices, cmap=custom_cmap, norm=norm, s=5)

    # Create legend elements
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='Neither Predicted',  markersize=10, markerfacecolor=all_colors[0], markeredgecolor='k'),
        Line2D([0], [0], marker='o', color='w', label=f'{pred_type1} Only', markersize=10, markerfacecolor=all_colors[1], markeredgecolor='k'),
        Line2D([0], [0], marker='o', color='w', label=f'{pred_type2} Only', markersize=10, markerfacecolor=all_colors[2], markeredgecolor='k'),
        Line2D([0], [0], marker='o', color='w', label='Both Predicted',     markersize=10, markerfacecolor=all_colors[3], markeredgecolor='k')
    ]
    plt.legend(handles=legend_elements, title="Prediction Combinations")

    plt.title(f'{what} in 2D {method} Space')
    plt.xlabel(f'{method} Axis 1')
    plt.ylabel(f'{method} Axis 2')
    plt.tight_layout()
    plt.show()



def show_regenerative(
    vals: np.ndarray,
    preds: np.ndarray,
    what: str = "Regenerative Cells",
    method: str = "UMAP"
):
    """
    Visualizes regenerative cell predictions in a 2D scatter plot.
    """
    all_colors = ['#D81B60', '#1E88E5'] # Colors for not regenerative and regenerative
    custom_cmap = ListedColormap(all_colors)

    plt.figure(figsize=(10, 8))

    bounds = np.array([-0.5, 0.5])  # Boundaries for color intervals
    norm = BoundaryNorm(boundaries=bounds, ncolors=len(all_colors))

    # Scatter plot colored by predictions
    plt.scatter(vals[:, 0], vals[:, 1], c=preds, cmap=custom_cmap, norm=norm, s=5)

    # Create legend elements
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label=f'Not {what}',  markersize=10, markerfacecolor=all_colors[0], markeredgecolor='k'),
        Line2D([0], [0], marker='o', color='w', label=f'{what}', markersize=10, markerfacecolor=all_colors[1], markeredgecolor='k'),
    ]
    plt.legend(handles=legend_elements)

    plt.title(f'{what} in 2D {method} Space')
    plt.xlabel(f'{method} Axis 1')
    plt.ylabel(f'{method} Axis 2')
    plt.tight_layout()
    plt.show()


def show_regenerative_2(
    vals: np.ndarray,
    preds1: np.ndarray,
    preds2: np.ndarray,
    what: str = "Regenerative Cells",
    method: str = "UMAP",
    pred_type1: str = "Method 1",
    pred_type2: str = "Method 2"
):
    """
    Visualizes two disjoint sets of regenerative cell predictions in a 2D scatter plot using three colors.
    """
    # Define three colors for prediction combinations:
    # {~preds1 and ~preds2}, {preds1}, {~preds1 and preds2}
    all_colors = ['#D81B60', '#1E88E5', '#FFC107']
    custom_cmap = ListedColormap(all_colors)

    # Calculate color index: 0 if none, 1 if preds1, 2 if preds2 (and not preds1)
    color_indices = np.where(preds1, 1, np.where(preds2, 2, 0))

    plt.figure(figsize=(10, 8))

    bounds = np.array([-0.5, 0.5, 1.5, 2.5])  # Boundaries for color intervals
    norm = BoundaryNorm(boundaries=bounds, ncolors=len(all_colors))

    # Scatter plot colored by prediction combinations
    plt.scatter(vals[:, 0], vals[:, 1], c=color_indices, cmap=custom_cmap, norm=norm, s=5)

    # Create legend elements
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='None', markersize=10,
               markerfacecolor=all_colors[0], markeredgecolor='k'),
        Line2D([0], [0], marker='o', color='w', label=pred_type1, markersize=10,
               markerfacecolor=all_colors[1], markeredgecolor='k'),
        Line2D([0], [0], marker='o', color='w', label=pred_type2, markersize=10,
               markerfacecolor=all_colors[2], markeredgecolor='k'),
    ]
    plt.legend(handles=legend_elements, title="Predictions")

    plt.title(f'{what} in 2D {method} Space')
    plt.xlabel(f'{method} Axis 1')
    plt.ylabel(f'{method} Axis 2')
    plt.tight_layout()
    plt.show()


def compare_regenerative_3(
    vals: np.ndarray,
    preds1: np.ndarray,
    preds2: np.ndarray,
    preds3: np.ndarray,
    what: str = "Regenerative Cells",
    method: str = "UMAP",
    pred_type1: str = "Method 1",
    pred_type2: str = "Method 2",
    pred_type3: str = "Method 3"
):
    """
    Compares three sets of regenerative cell predictions in a 2D scatter plot using eight colors.
    """
    # Define 2^3=8 colors for all prediction combinations
    all_colors = ['#808080', '#0000FF', '#008000', '#A52A2A', '#FF00FF', '#FFFF00', '#00FFFF', '#FF0000']
    custom_cmap = ListedColormap(all_colors)

    # Calculate color index based on three predictions (binary to decimal conversion)
    color_indices = (preds3 * 4) + (preds2 * 2) + preds1

    plt.figure(figsize=(10, 8))

    bounds = np.array([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]) # Boundaries for color intervals
    norm = BoundaryNorm(boundaries=bounds, ncolors=len(all_colors))

    # Scatter plot colored by prediction combinations
    plt.scatter(vals[:, 0], vals[:, 1], c=color_indices, cmap=custom_cmap, norm=norm, s=5)

    # Create legend elements for all 8 combinations
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='None Predicted', markersize=10, markerfacecolor=all_colors[0], markeredgecolor='k'), # 000
        Line2D([0], [0], marker='o', color='w', label=f'{pred_type1} Only', markersize=10, markerfacecolor=all_colors[1], markeredgecolor='k'),        # 001
        Line2D([0], [0], marker='o', color='w', label=f'{pred_type2} Only', markersize=10, markerfacecolor=all_colors[2], markeredgecolor='k'),        # 010
        Line2D([0], [0], marker='o', color='w', label=f'{pred_type1} & {pred_type2} Only', markersize=10, markerfacecolor=all_colors[3], markeredgecolor='k'), # 011
        Line2D([0], [0], marker='o', color='w', label=f'{pred_type3} Only', markersize=10, markerfacecolor=all_colors[4], markeredgecolor='k'),        # 100
        Line2D([0], [0], marker='o', color='w', label=f'{pred_type1} & {pred_type3} Only', markersize=10, markerfacecolor=all_colors[5], markeredgecolor='k'), # 101
        Line2D([0], [0], marker='o', color='w', label=f'{pred_type2} & {pred_type3} Only', markersize=10, markerfacecolor=all_colors[6], markeredgecolor='k'), # 110
        Line2D([0], [0], marker='o', color='w', label='All Predicted', markersize=10, markerfacecolor=all_colors[7], markeredgecolor='k')  # 111
    ]

    plt.legend(handles=legend_elements, title="Prediction Combinations", bbox_to_anchor=(1.05, 1), loc='upper left') # Adjust legend position

    plt.title(f'{what} in 2D {method} Space')
    plt.xlabel(f'{method} Axis 1')
    plt.ylabel(f'{method} Axis 2')
    plt.tight_layout()
    plt.show()


def cluster_heatmap_2(
    z: np.ndarray,
    clusters: np.ndarray,
    avg_topics: dict,
    num_clusters: int = None,
    method: str = "",
    val: str = "Cluster Average",
    legend: str = ""
):
    """
    Generates a heatmap-like scatter plot of clusters in 2D space, colored by average topic values.
    """
    # Assert that the number of data points matches the number of cluster assignments
    assert z.shape[0] == clusters.shape[0], (
        f"Shape mismatch: z has {z.shape[0]} rows but clusters has {clusters.shape[0]} elements."
    )

    if num_clusters is None:
        num_clusters = len(np.unique(clusters))

    cmap = plt.cm.viridis  # Colormap for heatmap

    fig, ax = plt.subplots(figsize=(10, 8))

    unique_clusters = np.unique(clusters)
    for cluster_id in unique_clusters:
        points_in_cluster = z[clusters == cluster_id] # Points in current cluster
        avg_value = avg_topics.get(cluster_id, 0.5)  # Get avg_topic value, default to 0.5 if missing
        color = cmap(avg_value) # Get color from colormap

        # Scatter plot for each cluster, colored by average topic value
        ax.scatter(
            points_in_cluster[:, 0],
            points_in_cluster[:, 1],
            color=color,
            s=5,
            label=f"Cluster {cluster_id}" if num_clusters <= 25 else None # Label clusters if num_clusters is small
        )

    # Create ScalarMappable for colorbar
    sm = cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([]) # Need to set_array for ScalarMappable to work

    fig.colorbar(sm, ax=ax, label=legend) # Add colorbar

    ax.set_title(f'{val} Heatmap of Clusters in 2D {method} Space')
    ax.set_xlabel(f'{method} Axis 1')
    ax.set_ylabel(f'{method} Axis 2')

    plt.show()


def heatmap_2(
    z: np.ndarray,
    cell_values: np.ndarray = None,
    method: str = "",
    val: str = "Cell Value",
    legend: str = ""
):
    """
    Generates a 2D heatmap scatter plot colored by cell values.
    """
    cmap = plt.cm.viridis  # Colormap for heatmap

    if cell_values is None:
        cell_values = np.ones(z.shape[0]) * 0.5 # Default cell values if not provided

    fig, ax = plt.subplots(figsize=(10, 8))

    # Scatter plot colored by cell values
    scatter = ax.scatter(z[:, 0], z[:, 1], c=cell_values, cmap=cmap, s=5)

    fig.colorbar(scatter, ax=ax, label=legend) # Add colorbar

    ax.set_title(f'{val} Heatmap in 2D {method} Space')
    ax.set_xlabel(f'{method} Axis 1')
    ax.set_ylabel(f'{method} Axis 2')

    plt.show()
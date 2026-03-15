import scanpy as sc
from itertools import chain
import pandas as pd

class GeneFilter:
    def __init__(self, ctr_expr: dict, cut_expr: dict, min_cells: int = 0, min_disp: int = 0, mode="OR"):
        mode = mode.upper()
        if mode not in ["ALL", "OR", "AND"]:
            raise NotImplemented
        
        if not ctr_expr and not cut_expr:
            self.filter = None
        else:
            self.create_filter(ctr_expr, cut_expr, min_cells, min_disp, mode)

    def create_filter(self, ctr_expr: dict, cut_expr: dict, min_cells: int = 0, min_disp: int = 0, mode="OR"):
        num_genes = next(iter(cut_expr.values())).shape[1]

        if min_disp <= 0 and min_cells <= 0:
            self.filter = [True for _ in range(num_genes)]
            return gene_filter 

        # A gene needs to be acceptable in any of the expression data.
        if mode == "OR" or mode == "ALL":
            final_filter = [False for _ in range(num_genes)]
        elif mode == "AND":
            final_filter = [True for _ in range(num_genes)]
        else:
            raise NotImplemented

        if mode == "ALL":
            combined_data = pd.concat(chain(ctr_expr.values(), cut_expr.values()))
            adata_all = sc.AnnData(combined_data)

            if min_cells > 0 and min_disp > 0:
                gene_subset_all, _ = sc.pp.filter_genes(adata_all, min_cells=min_cells, inplace=False)
                highly_variable_genes_all = sc.pp.highly_variable_genes(adata_all, min_disp=min_disp, inplace=False)
                combined_filter_all = gene_subset_all & highly_variable_genes_all['highly_variable'].values
                final_filter = combined_filter_all

            elif min_cells > 0:
                gene_subset_all, _ = sc.pp.filter_genes(adata_all, min_cells=min_cells, inplace=False)
                final_filter = gene_subset_all

            elif min_disp > 0:
                highly_variable_genes_all = sc.pp.highly_variable_genes(adata_all, min_disp=min_disp, inplace=False)
                gene_subset_all = highly_variable_genes_all['highly_variable'].values
                final_filter = gene_subset_all

        elif min_cells > 0 and min_disp > 0:
            for data in chain(ctr_expr.values(), cut_expr.values()):
                adata = sc.AnnData(data)

                gene_subset, _ = sc.pp.filter_genes(adata, min_cells=min_cells, inplace=False)

                highly_variable_genes = sc.pp.highly_variable_genes(adata, min_disp=min_disp, inplace=False)

                combined_filter = gene_subset  & highly_variable_genes['highly_variable'].values

                final_filter = final_filter | combined_filter if mode == "OR" else final_filter & combined_filter

        elif min_cells > 0:
            for data in chain(ctr_expr.values(), cut_expr.values()):
                adata = sc.AnnData(data)

                gene_subset, _ = sc.pp.filter_genes(adata, min_cells=min_cells, inplace=False)

                final_filter = final_filter | gene_subset if mode == "OR" else final_filter & gene_subset
        elif min_disp > 0:
            for data in chain(ctr_expr.values(), cut_expr.values()):
                adata = sc.AnnData(data)

                highly_variable_genes = sc.pp.highly_variable_genes(adata, min_disp=min_disp, inplace=False)
                gene_subset = highly_variable_genes['highly_variable'].values

                final_filter = final_filter | gene_subset if mode == "OR" else final_filter & gene_subset

        # Find the selected gene names for the filter
        gene_names = sc.AnnData(next(iter(cut_expr.values()))).var_names
        gene_filter = gene_names[final_filter]

        self.filter = gene_filter

        return gene_filter
    
    def apply_filter(self, expr_data: pd.DataFrame):
        if self.filter is None:
            raise ValueError("Filter is not created yet")
        
        adata = sc.AnnData(expr_data)
        filtered_expr_data = adata[:, self.filter].to_df()
        
        return filtered_expr_data
    
        
    def apply_filter_all(self, ctr_expr: dict, cut_expr: dict, inplace: bool = False):
        if self.filter is None:
            raise ValueError("Filter is not created yet")
        
        filtered_cut_expr = {}
        filtered_ctr_expr = {}

        for ident, expr in ctr_expr.items():
            filtered_ctr_expr[ident] = self.apply_filter(expr_data=expr)
        
        for ident, expr in cut_expr.items():
            filtered_cut_expr[ident] = self.apply_filter(expr_data=expr)

        if inplace:
            ctr_expr.clear()
            ctr_expr.update(filtered_ctr_expr)
            cut_expr.clear()
            cut_expr.update(filtered_cut_expr)

        return filtered_ctr_expr, filtered_cut_expr
    
    def set_filter(self, filter):
        self.filter = filter
        
    def num_genes(self):
        if self.filter is None:
            return 0
        
        return len(self.filter)

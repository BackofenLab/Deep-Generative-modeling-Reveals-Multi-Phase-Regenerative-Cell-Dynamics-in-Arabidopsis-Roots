import os
import pandas as pd
import gc

DEFAULT_PREFIX = ".." + os.sep + "Arabidopsis_scRNAseq" + os.sep

class ExpressionDataReader:
    def __init__(self, data_prefix: str = None, ctridents: list = None, cutidents: list = None):

        if data_prefix is None or len(data_prefix) == 0:
            self.data_prefix = DEFAULT_PREFIX
        else:
            self.data_prefix = data_prefix

        if ctridents is None or len(ctridents) == 0:
            self.ctridents = ["ctr4h", "ctr914", "ctr224", "CTR36h"]
        else:
            self.ctridents = ctridents

        if cutidents is None or len(cutidents) == 0:
            self.cutidents = ["cut4h", "cut9h", "cut14h", "cut24h", "CUT36H"]
        else:
            self.cutidents = cutidents

    def read_ann(self, ann_file: str = "All_cells_Annotation_Clusters.csv", sep: str = '\t'):
        ann_file_path = os.path.join(self.data_prefix, ann_file)
        cells_ann = pd.read_csv(ann_file_path, sep=sep)

        ctr_ann = dict()
        cut_ann = dict()

        for ident in self.ctridents:
            ctr_ann[ident] = cells_ann[cells_ann["orig.ident"] == ident]

        for ident in self.cutidents:
            cut_ann[ident] = cells_ann[cells_ann["orig.ident"] == ident]

        # Clean up
        del cells_ann
        gc.collect()

        return ctr_ann, cut_ann

    def read_data(self, ctr_ann: dict, cut_ann: dict, data_postfix: str = ".normalised.tsv"):
        ctr_expr = dict()
        cut_expr = dict()

        for ident in self.ctridents:
            expr_file = ident + data_postfix
            expr_file_path = os.path.join(self.data_prefix, expr_file)

            # Read data
            expr_data = pd.read_csv(expr_file_path, sep='\t', header=0, index_col=0)

            # Align it with annotation
            cell_names = ctr_ann[ident]["rnames"]

            ctr_expr[ident] = expr_data[cell_names].transpose()

        for ident in self.cutidents:
            expr_file = ident + data_postfix
            expr_file_path = os.path.join(self.data_prefix, expr_file)

            # Read data
            expr_data = pd.read_csv(expr_file_path, sep='\t', header=0, index_col=0)

            # Align it with annotation
            cell_names = cut_ann[ident]["rnames"]
            cut_expr[ident] = expr_data[cell_names].transpose()

        return ctr_expr, cut_expr
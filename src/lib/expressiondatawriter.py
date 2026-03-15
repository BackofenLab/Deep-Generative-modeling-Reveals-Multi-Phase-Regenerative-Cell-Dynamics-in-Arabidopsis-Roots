import os
import pandas as pd

# Define a default output directory (you can change this as needed)
DEFAULT_OUTPUT_PREFIX = os.path.join("..", "Arabidopsis_scRNAseq", "processed")

class ExpressionDataWriter:
    def __init__(self, output_prefix: str = None):
        if output_prefix is None or len(output_prefix) == 0:
            self.output_prefix = DEFAULT_OUTPUT_PREFIX
        else:
            self.output_prefix = output_prefix

        # Create the output directory if it doesn't exist.
        if not os.path.exists(self.output_prefix):
            os.makedirs(self.output_prefix)

    def write_annotations(self, ctr_ann: dict, cut_ann: dict,
                          filename_suffix: str = "_annotations.tsv",
                          sep: str = "\t", index: bool = False):
        # Write control annotations.
        for ident, df in ctr_ann.items():
            output_file = os.path.join(self.output_prefix, ident + filename_suffix)
            df.to_csv(output_file, sep=sep, index=index)
            print(f"Control annotations for '{ident}' written to {output_file}")

        # Write cut annotations.
        for ident, df in cut_ann.items():
            output_file = os.path.join(self.output_prefix, ident + filename_suffix)
            df.to_csv(output_file, sep=sep, index=index)
            print(f"Cut annotations for '{ident}' written to {output_file}")

    def write_expression_data(self, ctr_expr: dict, cut_expr: dict,
                              file_postfix: str = ".processed.tsv",
                              sep: str = "\t"):
        # Write control expression data.
        for ident, df in ctr_expr.items():
            df = df.transpose()
            output_file = os.path.join(self.output_prefix, ident + file_postfix)
            df.to_csv(output_file, sep=sep, header=True, index=True)
            print(f"Control expression data for '{ident}' written to {output_file}")

        # Write cut expression data.
        for ident, df in cut_expr.items():
            df = df.transpose()
            output_file = os.path.join(self.output_prefix, ident + file_postfix)
            df.to_csv(output_file, sep=sep, header=True, index=True)
            print(f"Cut expression data for '{ident}' written to {output_file}")

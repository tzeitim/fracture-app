# Data loading functions
import polars as pl
from pathlib import Path
from shiny import reactive, ui
from .config import SYSTEM_PREFIXES

def load_database(database_path):
    """Load and prepare the database of available datasets"""
    db = (
        pl.read_csv(database_path, has_header=False)
        .rename({'column_1':'full_path'})
        .with_columns(pl.col('full_path').str.split("/").alias('split'))
        .with_columns(name=pl.col('split').list.get(-3) +"::"+ pl.col('split').list.get(-2))
        .drop('split')
        .sort('name')
    )
    
    # Create a dictionary where keys are the dataset names and values are the file paths
    return {i:ii for i,ii in db.iter_rows()}

def load_data(input_type, file_info, system_prefix=None, remote_path=None,
              sample_umis=False, sample_n_umis=100, sample_min_reads=100, sample_max_reads=1000, provided_umi=None):
    """Load data based on input type and parameters"""
    try:
        if input_type == "upload" and file_info is not None:
            file_path = file_info[0]["datapath"]
        elif input_type == "local" and file_info is not None:
            file_path = file_info
        elif input_type == "remote" and remote_path:
            prefix = SYSTEM_PREFIXES[system_prefix]
            file_path = prefix + remote_path
        else:
            return None, "No valid input choices"

        if not Path(file_path).exists():
            return None, f"File not found: {file_path}"

        # Handle provided UMI - takes priority over sampling
        if provided_umi and provided_umi.strip():
            df = (
                pl.scan_parquet(file_path)
                .filter(pl.col('umi') == provided_umi.strip())
                .collect(engine="streaming")
            )
            if df.shape[0] == 0:
                return None, f"Provided UMI '{provided_umi.strip()}' not found in dataset"
        elif sample_umis:
            # First, get unique UMIs that meet the read count criteria
            available_umis = (
                pl.scan_parquet(file_path)
                .filter(pl.col('reads') >= sample_min_reads)
                .filter(pl.col('reads') <= sample_max_reads)
                .select('umi')
                .unique()
                .collect(engine="streaming")
            )

            if available_umis.shape[0] == 0:
                return None, f"No UMIs found with reads between {sample_min_reads} and {sample_max_reads}"

            # Sample only as many UMIs as are available
            actual_sample_size = min(sample_n_umis, available_umis.shape[0])

            if actual_sample_size < sample_n_umis:
                import logging
                logger = logging.getLogger("fracture_app")
                logger.warning(f"Only {actual_sample_size} UMIs available (requested {sample_n_umis}), sampling all available UMIs")

            sampled_umis = available_umis.sample(n=actual_sample_size)['umi'].to_list()

            # Now get all rows for the sampled UMIs
            df = (
                pl.scan_parquet(file_path)
                .filter(pl.col('umi').is_in(sampled_umis))
                .collect(engine="streaming")
            )
        else:
            df = pl.read_parquet(file_path)

        return df, file_path
    except Exception as e:
        return None, f"Error loading data: {str(e)}"

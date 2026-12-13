from src.config import CFG
from src.dataset_builder import load_or_create_dataset
from src.train import train_proposed_single_split, train_baselines

if __name__ == "__main__":
    CFG.make_dirs()
    print("Creating/loading data...")
    _, _, metadata = load_or_create_dataset(CFG)
    print("Data source:", metadata["data_source"].value_counts().to_dict())
    print("Training proposed YieldNet-ST...")
    _, raw, cal = train_proposed_single_split(CFG)
    print("Raw metrics:", raw)
    print("Calibrated metrics:", cal)
    print("Training baselines...")
    print(train_baselines(CFG))
    print("Done. See outputs/ for models, metrics, and plots.")

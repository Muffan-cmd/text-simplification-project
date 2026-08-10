"""
Loads WikiLarge (training) and ASSET (validation/test)
"""
from datasets import load_dataset

def load_wikilarge():

    dataset = load_dataset("eilamc14/wikilarge-clean")
    return dataset

def load_asset():

    dataset = load_dataset("facebook/asset", "simplification")
    return dataset

def main():
    print("Loading WikiLarge...")
    wikilarge = load_wikilarge()
    print(wikilarge)
    print("\nExample WikiLarge pair:")
    print(wikilarge["train"][0])

    print("\nLoading ASSET...")
    asset = load_asset()
    print(asset)
    print("\nExample ASSET entry:")
    print(asset["validation"][0])




if __name__ == "__main__":
    main()
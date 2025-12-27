# import pickle
# import numpy as np
# import os
# from multiprocessing import Pool
# import tqdm

# def save_single_file(args):
#     key, data, save_path = args
#     save_dir = os.path.join(save_path, key.split("/")[0])
#     os.makedirs(save_dir, exist_ok=True)
#     file_path = os.path.join(save_dir, key.split("/")[1].replace(".npz", ".pkl"))
#     with open(file_path, 'wb') as f:
#         pickle.dump(data[key], f)
#     return key

# def main():
#     path = "/home/boaoshi/vggt/scripts/vit_feature.pkl"
#     save_path = "./vit_feature"
#     os.makedirs(save_path, exist_ok=True)
    
#     print("Loading main data file...")
#     data = pickle.load(open(path, "rb"))
#     print(f"Loaded {len(data)} keys")
    
#     # Prepare arguments for multiprocessing
#     args_list = [(key, data, save_path) for key in data.keys()]
    
#     # Use all available CPU cores
#     num_workers = 16
#     print(f"Using {num_workers} workers")
    
#     # Process with progress bar
#     with Pool(processes=num_workers) as pool:
#         results = list(tqdm.tqdm(
#             pool.imap(save_single_file, args_list),
#             total=len(args_list),
#             desc="Saving files"
#         ))
    
#     print(f"Successfully saved {len(results)} files")

# if __name__ == "__main__":
#     main()
import pickle
import numpy as np
import os
import tqdm

def main():
    path = "/home/boaoshi/vggt/scripts/vit_feature.pkl"
    save_path = "./vit_feature"
    os.makedirs(save_path, exist_ok=True)
    
    print("Loading data...")
    with open(path, 'rb') as f:
        data = pickle.load(f)
    
    keys = list(data.keys())
    print(f"Processing {len(keys)} keys")
    
    # Process sequentially but save frequently
    for i, key in enumerate(tqdm.tqdm(keys, desc="Saving files")):
        
        save_dir = os.path.join(save_path, key.split("/")[0])
        os.makedirs(save_dir, exist_ok=True)
        file_path = os.path.join(save_dir, key.split("/")[1].replace(".npz", ".pkl"))
        with open(file_path, 'wb') as f:
            pickle.dump(data[key], f)
        
        # Free memory by deleting processed items (if data is dict-like)
        if hasattr(data, '__delitem__'):
            del data[key]
        
        # Save progress every 100 files
        if i % 100 == 0:
            print(f"Progress: {i}/{len(keys)}")
    
    print("Done!")

if __name__ == "__main__":
    main()
import numpy as np
import os

def split_dataset(input_path, train_path, test_path, train_size=40000):
    """
    Loads a dataset, splits it into training and testing sets, and saves them.

    Parameters
    ----------
    input_path : str
        Path to the input .npz file.
    train_path : str
        Path to save the training .npz file.
    test_path : str
        Path to save the testing .npz file.
    train_size : int, optional
        The number of samples to include in the training set, by default 40000.
    """
    print(f"Loading data from {input_path}...")
    data = np.load(input_path)
    
    # Extract all arrays from the dataset
    spectra = data["spectra"]
    param_keys = [key for key in data.keys() if key != "spectra"]
    params = {key: data[key] for key in param_keys}

    print(f"Splitting data into {train_size} training samples and {len(spectra) - train_size} testing samples...")

    # Split the spectra
    train_spectra = spectra[:train_size]
    test_spectra = spectra[train_size:]

    # Split the parameters
    train_params = {key: value[:train_size] for key, value in params.items()}
    test_params = {key: value[train_size:] for key, value in params.items()}

    print(f"Saving training data to {train_path}...")
    np.savez(train_path, spectra=train_spectra, **train_params)

    print(f"Saving testing data to {test_path}...")
    np.savez(test_path, spectra=test_spectra, **test_params)

    print("\nSplit complete.")

if __name__ == "__main__":
    # Define the paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sim_data_dir = os.path.join(base_dir, "")
    
    input_file = os.path.join(sim_data_dir, "gaussian_mixture_dataset_5k.npz")
    train_file = os.path.join(sim_data_dir, "training_4k.npz")
    test_file = os.path.join(sim_data_dir, "testing_1k.npz")

    # Run the split
    split_dataset(input_file, train_file, test_file, train_size=4000)

import numpy as np
import os

# Define a list of file paths
file_paths = [
    '/home/sh0/S4068570/wsdm25/NN-based-modal/experiments/experiment_2/fix_500_nDCG_1.txt',
    '/home/sh0/S4068570/wsdm25/NN-based-modal/experiments/experiment_2/fix_500_nDCG_1.txt',
    '/home/sh0/S4068570/wsdm25/NN-based-modal/experiments/experiment_2/fix_500_nDCG_1.txt',
    '/home/sh0/S4068570/wsdm25/NN-based-modal/experiments/experiment_2/fix_500_nDCG_1.txt',
    '/home/sh0/S4068570/wsdm25/NN-based-modal/experiments/experiment_2/fix_500_nDCG_1.txt'
]

# Initialize an empty list to hold the arrays
data_arrays = []

# Loop over each file path, read the data, and append it to the list
for file_path in file_paths:
    if os.path.exists(file_path):
        data = np.loadtxt(file_path)
        data_arrays.append(data)
    else:
        print(f"File {file_path} not found.")

# Concatenate all arrays into one
if data_arrays:
    combined_array = np.vstack(data_arrays)
    
    # Output the combined array to a new text file
    output_path = '/home/sh0/S4068570/wsdm25/NN-based-modal/experiments/experiment_2/fix_500_nDCG.txt'
    np.savetxt(output_path, combined_array, fmt='%f')
    print(f"Combined file saved to {output_path}")
else:
    print("No data arrays to concatenate.")
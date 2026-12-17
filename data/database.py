import os
import pandas as pd

def collect_dataset_paths(base_dir,config):
    input_paths = []
    target_paths = []
    mask_paths = []

    for patient_dir in os.listdir(base_dir):
        if not os.path.isdir(os.path.join(base_dir, patient_dir)):
            continue
        patient_path = os.path.join(base_dir, patient_dir)
        input_path = os.path.join(patient_path, "output", config["input_fn"])
        target_path = os.path.join(patient_path, "output", config["target_fn"])
        mask_path = os.path.join(patient_path, "output", config["mask_fn"])
        
        if os.path.exists(input_path) and os.path.exists(target_path) and os.path.exists(mask_path):
            input_paths.append(input_path)
            target_paths.append(target_path)
            mask_paths.append(mask_path)
        else:
            print(f"Skipping {patient_dir} due to missing input or target image")

    # Create a pandas dataframe
    database_content = pd.DataFrame({
        'ID': [os.path.basename(os.path.dirname(os.path.dirname(p))) for p in input_paths],
        'input_path': input_paths,
        'target_path': target_paths,
        'mask_path': mask_paths
    })

    return database_content

def collect_database(config, keep_method='both'):
    path = config["database_path"]
    info_path = config["database_set_path"]
    
    if config["database_mode"] == "SynthRAD":
        database_info = pd.read_csv(info_path, sep=',')
        database_content = collect_dataset_paths(path,config)

        merged_database = pd.merge(database_info, database_content, how='outer', on='ID', indicator="info_vs_files")
        database = merged_database[merged_database['info_vs_files'] == keep_method]

    if config["database_mode"] == "autoseg":
        database_info = pd.read_csv(info_path, sep=',')
        database_info = database_info.drop(columns=['Patient_ID'])
        database_info['Set'] = database_info['Set'].str.lower()
        
        database_content = collect_dataset_paths(path,config)
        
        merged_database = pd.merge(database_info, database_content, how='outer', on='ID', indicator="info_vs_files")
        database = merged_database[merged_database['info_vs_files'] == keep_method]
    
    return database

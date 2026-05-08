

import time, sys, os, importlib
sys.path.insert(0, os.path.dirname(__file__))

STEPS = [
    ('01_data_cleaning',       'Step 1: Data Cleaning'),
    ('02_feature_engineering', 'Step 2: Feature Engineering & Merging'),
    ('02b_sql_database',       'Step 2b: SQL Database & Queries'),
    ('03_eda_visualization',   'Step 3: EDA & Visualization'),
    ('04_model',               'Step 4: Linear Regression & Evaluation'),
]

def run_step(module_name, label):
    
    t0 = time.time()
    mod = importlib.import_module(module_name)
    mod.main()
    
def main():
    t0 = time.time()
    for module_name, label in STEPS:
        run_step(module_name, label)
    
   

if __name__ == '__main__':
    main()
print("Done with pipeline!")
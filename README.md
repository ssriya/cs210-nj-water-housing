CS210 Final Project Sriya Sadhu
Predicting Housing Prices Using Water Utility and Water Quality Indicators in New Jersey
1. Create a file called nj_final and download all of the github material into it.
2. 
The raw water quality file (`data/Result.csv`) is too large for the  GitHub. To reproduce the pipeline from scratch, download NJ water quality records from the National Water Quality Monitoring Council Water Quality Portal:
https://www.waterqualitydata.us/beta/#mimeType=csv&providers=NWIS&providers=STORET


Filter by State: New Jersey, and then all counties, all cites. On the next page click all check boxes and filter the data from 01-01-2000 to 05/07-2025. All media and all characteristic groups. Then monitoring location and comma seperated data

Alternatively, the cleaned files (`water_clean.csv`, `housing_clean.csv`, `merged_data.csv`) are included so you can run steps 1 onwards without the raw file.
3. Install dependencies:

pip install pandas numpy matplotlib seaborn scikit-learn
4. Run the pipeline:
python src/pipeline.py

This should run the data, dashboard, and plots.
The datasources I used are : National Water Quality Monitoring Council Water Quality Portal Zillow Home Value Index which are already in the files.

5. Once the pipleline is done running, run:
python -m http.server 8000 
This way the dashboard opens on a browser. Now open a browser to this link to access the dashboard http://localhost:8000/dashboard/index.html

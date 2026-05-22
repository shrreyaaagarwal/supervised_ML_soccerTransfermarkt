# Data Notes

This project uses the working `final_ML_data.csv` dataset from the original `PSYC540_ML` project folder.

The data combines professional soccer player market values with player, team, league, and gameplay variables. Market-value data appears to have been collected from Transfermarkt, and gameplay/league data appears to have been merged from course project data sources.

Before making the repository public, verify that the source data can be redistributed. If redistribution is not allowed, keep the repository private or replace raw data files with instructions for recreating the dataset.

Known modeling columns:

- `Nation`
- `Position`
- `Squad`
- `Competition`
- `Age`
- `MP`
- `Starts`
- `Min`
- `Gls`
- `Ast`
- `xG`
- `xAG`
- `Market_Values`

The ZIP archive named `PSYC 540 Project.zip` contained an alternate `final_ML_data.csv` with missing values in modeling columns. This cleaned version uses the `PSYC540_ML` dataset, which has no missing values in the required modeling columns.

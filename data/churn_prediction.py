# Import the pandas library, which is the industry standard for data manipulation and analysis in Python.
# We use the alias 'pd' by convention, which makes the code shorter and more readable.
import pandas as pd

# Define the file path to your dataset.
# Since your notebook 'churn_analysis.ipynb' is in the project's root directory
# and the CSV file is inside the 'data' sub-directory, this is the correct relative path.
# Using relative paths makes your project portable, meaning it will work on another computer
# without changing the code, as long as the folder structure is the same.
file_path = 'data/WA_Fn-UseC_-Telco-Customer-Churn.csv'

# Use the pandas 'read_csv()' function to load the data from the specified file path.
# This function reads the CSV file, parses it, and loads it into a pandas DataFrame.
# We store this new DataFrame object in a variable, conventionally named 'df' (short for DataFrame).
df = pd.read_csv(file_path)
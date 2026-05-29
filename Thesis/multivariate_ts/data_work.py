import pandas as pd

# 1. Load your monthly data
# Replace 'data/Unemployment_Rate.csv' with your actual file path
df = pd.read_csv('data/Unemployment_Rate.csv',usecols=['Date', 'Unemployment_Rate'])

# 2. Convert 'Date' to a datetime object 
# (This works whether your dates are '2000-01-01' or 'Jan 2000')
df['Date'] = pd.to_datetime(df['Date'])

# 3. Resample to Quarterly using the mean
# 'QE' = Quarter End. We use .mean() to average the three months.
quarterly_df = df.resample('QE', on='Date').mean()

# 4. Format the Date column to yyyy-Qx (e.g., 2000-Q1)
# We convert to a PeriodIndex and then format the string
quarterly_df.index = quarterly_df.index.to_period('Q').strftime('%Y-Q%q')
quarterly_df.index.name = 'Date'

# 5. Export to CSV
# float_format='%.1f' is key: it forces exactly 1 decimal place (e.g., 6.0 instead of 6)
quarterly_df.to_csv('data/unused_data/Unemployment_quarterly.csv', float_format='%.1f')

print("Aggregation complete. Formatting applied: yyyy-Qx and 1 decimal place.")


import pandas as pd

# 1. Load your monthly data
# Replace 'data/Unemployment_Rate.csv' with your actual file path
df = pd.read_csv('data/Inflation data monthly.csv',usecols=['Date', 'Inflation'])

# 2. Convert 'Date' to a datetime object 
# (This works whether your dates are '2000-01-01' or 'Jan 2000')
df['Date'] = pd.to_datetime(df['Date'])

# 3. Resample to Quarterly using the mean
# 'QE' = Quarter End. We use .mean() to average the three months.
quarterly_df = df.resample('QE', on='Date').mean()

# 4. Format the Date column to yyyy-Qx (e.g., 2000-Q1)
# We convert to a PeriodIndex and then format the string
quarterly_df.index = quarterly_df.index.to_period('Q').strftime('%Y-Q%q')
quarterly_df.index.name = 'Date'

# 5. Export to CSV
# float_format='%.1f' is key: it forces exactly 1 decimal place (e.g., 6.0 instead of 6)
quarterly_df.to_csv('data/Inflation.csv', float_format='%.1f')

print("Aggregation complete. Formatting applied: yyyy-Qx and 1 decimal place.")
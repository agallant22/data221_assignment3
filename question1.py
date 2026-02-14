import pandas

crime_data = pandas.read_csv("crime.csv")

violent_crimes = crime_data["ViolentCrimesPerPop"]

mean = violent_crimes.mean()
median = violent_crimes.median()
standard_deviation = violent_crimes.std()
minimum = violent_crimes.min()
maximum = violent_crimes.max()

print(f"Mean: {mean}")
print(f"Median: {median}")
print(f"Standard Deviation: {standard_deviation}")
print(f"Minimum: {minimum}")
print(f"Maximum: {maximum}")

""" Since the mean is greater than the median, this indicates that the distribution is skewed slightly to the right (positive).

The mean would be more affected by extreme values, which is one of the reasons why we may be seeing the mean being larger
than the median. If there are arge outliers, this would pull the mean up because it accounts for every data point whereas
the median only really depends on the middle value so having outliers doesn't have any significant impact on it.
"""
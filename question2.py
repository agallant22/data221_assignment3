import matplotlib.pyplot as plt
import pandas
import matplotlib.pyplot

crime_data = pandas.read_csv("crime.csv")

violent_crimes = crime_data["ViolentCrimesPerPop"]

plt.hist(violent_crimes, edgecolor="black")
plt.title("Distribution of Violent Crimes Per Population")
plt.xlabel("Violent Crimes Per Population")
plt.ylabel("Frequency")
plt.show()

plt.boxplot(violent_crimes)
plt.title("Distribution of Violent Crimes Per Population")
plt.xlabel("Violent Crimes Per Population")
plt.ylabel("Frequency")
plt.show()

"""
The histogram shows us that the frequency rises for violent crimes per population as it approaches 0.
The data is skewed towards the left of the graph and the frequency decreases for violent crimes per population approaching 0.

The box plot shows us that the median frequency from this dataset is around 0.4. We can also tell that the middle 50 percent
range from around 0.2 to 0.6. This represents the interquartile range (IQR), while the lines above and below represent the other
25% on each side of the IQR.

The box plot does not indicate any outliers in this dataset as there are no indicators outside of the whiskers.
"""
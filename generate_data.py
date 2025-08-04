import pandas as pd
import numpy as np
import random
from datetime import datetime

# Set random seed for reproducibility
np.random.seed(42)

# US states
states = ['Alabama', 'Alaska', 'Arizona', 'Arkansas', 'California', 'Colorado', 'Connecticut', 
          'Delaware', 'Florida', 'Georgia', 'Hawaii', 'Idaho', 'Illinois', 'Indiana', 'Iowa', 
          'Kansas', 'Kentucky', 'Louisiana', 'Maine', 'Maryland', 'Massachusetts', 'Michigan', 
          'Minnesota', 'Mississippi', 'Missouri', 'Montana', 'Nebraska', 'Nevada', 'New Hampshire', 
          'New Jersey', 'New Mexico', 'New York', 'North Carolina', 'North Dakota', 'Ohio', 
          'Oklahoma', 'Oregon', 'Pennsylvania', 'Rhode Island', 'South Carolina', 'South Dakota', 
          'Tennessee', 'Texas', 'Utah', 'Vermont', 'Virginia', 'Washington', 'West Virginia', 
          'Wisconsin', 'Wyoming']

# State price factors (higher values = more expensive housing markets)
state_price_factors = {
    'California': 2.5, 'New York': 2.3, 'Massachusetts': 2.0, 'Hawaii': 2.8, 'Washington': 1.8,
    'Colorado': 1.7, 'Oregon': 1.6, 'New Jersey': 1.9, 'Maryland': 1.7, 'Connecticut': 1.8,
    'Virginia': 1.6, 'Utah': 1.5, 'Nevada': 1.4, 'Arizona': 1.4, 'Rhode Island': 1.6,
    'New Hampshire': 1.5, 'Florida': 1.5, 'Illinois': 1.4, 'Delaware': 1.5, 'Minnesota': 1.4,
    'Texas': 1.3, 'Georgia': 1.3, 'North Carolina': 1.2, 'Vermont': 1.5, 'Pennsylvania': 1.3,
    'Idaho': 1.3, 'Montana': 1.3, 'Maine': 1.3, 'Tennessee': 1.2, 'South Carolina': 1.2,
    'New Mexico': 1.1, 'Wisconsin': 1.2, 'Michigan': 1.1, 'Alaska': 1.4, 'Indiana': 1.0,
    'Missouri': 1.0, 'Louisiana': 1.0, 'Iowa': 1.0, 'Ohio': 1.0, 'Nebraska': 1.0,
    'Kentucky': 0.9, 'Alabama': 0.9, 'Kansas': 0.9, 'Wyoming': 1.0, 'South Dakota': 0.9,
    'North Dakota': 0.9, 'Arkansas': 0.8, 'Oklahoma': 0.9, 'West Virginia': 0.8, 'Mississippi': 0.8
}

# Generate 50,000 rows
num_rows = 50000
data = []

for _ in range(num_rows):
    # Generate features with realistic distributions
    square_feet = int(np.random.lognormal(7.5, 0.4))  # Most homes between 1000-4000 sq ft
    square_feet = max(min(square_feet, 10000), 500)  # Cap between 500 and 10000
    
    # Bedrooms correlate with square footage
    bedrooms = max(1, min(8, int(square_feet / 600 + np.random.normal(0, 0.5))))
    
    # Bathrooms correlate with bedrooms and square footage
    bathrooms_base = bedrooms * 0.75
    bathrooms = round(max(1, min(7, bathrooms_base + np.random.normal(0, 0.5))) * 2) / 2  # Allow half baths
    
    # Location (random US state)
    location = random.choice(states)
    
    # Stories (1-3, correlated with square footage)
    stories_prob = [0.7, 0.25, 0.05] if square_feet < 2000 else [0.3, 0.6, 0.1]
    stories = np.random.choice([1, 2, 3], p=stories_prob)
    
    # Age (0-100 years)
    age = int(np.random.exponential(20))
    age = min(100, age)  # Cap at 100 years
    
    # Walking score (0-100, normal distribution centered at 60)
    walking_score = int(np.clip(np.random.normal(60, 15), 0, 100))

    # School rating (1-10, normal distribution centered at 7)
    school_rating = int(np.clip(np.random.normal(7, 2), 1, 10))

    # Base price is correlated with square footage
    base_price = square_feet * 100
    
    # Adjust for other factors
    price = base_price * (1 + 0.1 * bedrooms + 0.15 * bathrooms + 0.2 * stories)

    # Age affects price (newer properties worth more)
    price = price * (1 - age * 0.005)

    # Location has a major impact
    price = price * state_price_factors[location]

    # Walking score and school rating impact (e.g., up to ±10% each)
    price = price * (1 + 0.001 * (walking_score - 60))  # 1% per 10 points above/below 60
    price = price * (1 + 0.01 * (school_rating - 7))  # 1% per point above/below 7
    
    # Add some random variation
    price = int(price * np.random.normal(1, 0.1))
    
    # Make sure price is within reasonable bounds
    price = max(50000, min(5000000, price))
    
    data.append([
        square_feet, bedrooms, bathrooms, location, stories, age,
        walking_score, school_rating, price
    ])

# Create DataFrame and save to CSV
df = pd.DataFrame(
    data,
    columns=[
        'Square_Feet', 'Bedrooms', 'Bathrooms', 'Location', 'Stories', 'Age',
        'Walking_Score', 'School_Rating', 'House_Price'
    ]
)

df.to_csv('/Users/zorquax/Documents/Projects/Machine-Learning/House-Classification/data/house_classification_dataset.csv', index=False)

print(f"Generated {num_rows} rows of house data")

# '22bf6a195e2b454ebffd609209b1c0dc'
import pandas as pd
import random

# We are creating a fake H&M dataset with the exact columns needed for the project
data = {
    'article_id': [],
    'prod_name': [],
    'product_type_name': [],
    'detail_desc': []
}

# Real-looking fashion data
adjectives = ["Floral", "Striped", "Cotton", "Linen", "Summer", "Casual", "Formal", "Velvet", "Silk", "Chunky"]
types = ["Dress", "T-shirt", "Trousers", "Blazer", "Sweater", "Skirt", "Shorts"]
colors = ["Blue", "Red", "Black", "White", "Beige", "Green", "Pink"]

print("Generating 500 mock fashion items...")

for i in range(500):
    # Create a unique ID (like 0108775015)
    art_id = f"{random.randint(1000000000, 9999999999)}"
    
    adj = random.choice(adjectives)
    col = random.choice(colors)
    typ = random.choice(types)
    
    # Example Name: "Floral Blue Dress"
    name = f"{adj} {col} {typ}"
    
    # Example Desc: "A casual Floral Blue Dress made of sustainable cotton."
    desc = f"A {adj.lower()} {col.lower()} {typ.lower()} perfect for the season. Features a tailored fit and sustainable materials."
    
    data['article_id'].append(art_id)
    data['prod_name'].append(name)
    data['product_type_name'].append(typ)
    data['detail_desc'].append(desc)

# Create DataFrame
df = pd.DataFrame(data)

# Save to the data folder
output_path = 'data/articles.csv'
df.to_csv(output_path, index=False)

print(f"SUCCESS! Mock dataset saved to {output_path}")
print(f"First 5 items:\n{df.head()}")
import pandas as pd
import random

class InventoryManager:
    def __init__(self, data_path='data/articles.csv'):
        # Load the data
        try:
            self.df = pd.read_csv(data_path)
        except FileNotFoundError:
            # Fallback for safety if file is missing
            self.df = pd.DataFrame(columns=['article_id', 'prod_name', 'detail_desc'])

        print("Initializing Mock Real-Time Inventory Database...")
        self.inventory_db = {}
        
        # Randomly assign stock
        if not self.df.empty:
            for art_id in self.df['article_id']:
                # Weighted random: mostly in stock (5, 10, 20), some out of stock (0)
                stock = random.choices([0, 5, 10, 20], weights=[0.3, 0.2, 0.3, 0.2])[0]
                self.inventory_db[str(art_id)] = stock
            
        print(f"Inventory Database loaded with {len(self.inventory_db)} SKUs.")

    def check_stock(self, article_id):
        # Returns the stock count for a given ID
        return self.inventory_db.get(str(article_id), 0)

    def get_product_details(self, article_id):
        row = self.df[self.df['article_id'].astype(str) == str(article_id)]
        if row.empty:
            return None
        return row.iloc[0].to_dict()

import sqlite3
import pandas as pd
import time
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import torch

def main():
    print("================================================================")
    print("    Python Pandas - SQLite Ads Campaign Demo                    ")
    print("================================================================")
    print("")
    print("This demo demonstrates a predictive modeling pipeline using")
    print("Pandas, Scikit-Learn, and PyTorch directly from a relational database.")
    print("It serves as a benchmark comparison to the PascalGPT TDataFrame implementation.")
    print("We predict whether a specific ad engagement results in a Purchase.")
    print("================================================================")
    print("")

    db_path = '../ad_campaign_db.sqlite'

    try:
        # Connect to SQLite
        conn = sqlite3.connect(db_path)

        # SQL Query representing the "Funnel" view
        sql_query = """
        SELECT 
          u.user_age, u.user_gender, u.country, 
          c.duration_days, c.total_budget, 
          a.ad_platform, a.ad_type, 
          e.time_of_day, 
          CASE WHEN e.event_type = 'Purchase' THEN 1 ELSE 0 END AS is_purchase 
        FROM ad_events e 
        JOIN users u ON e.user_id = u.user_id 
        JOIN ads a ON e.ad_id = a.ad_id 
        JOIN campaigns c ON a.campaign_id = c.campaign_id 
        ORDER BY e.timestamp ASC;
        """

        print("--- [BENCHMARK 1: SQL Query & Ingestion] ---")
        print("Executing Predictive SQL JOIN and loading to Pandas...")
        
        start_time = time.time()
        # Ingest data directly into a Pandas DataFrame
        df = pd.read_sql_query(sql_query, conn)
        end_time = time.time()
        
        print(f"SQL and Ingestion completed in {int((end_time - start_time) * 1000)} ms.")
        print(f"Dataframe loaded with {len(df)} rows.")
        
        print("")
        print("--- [Preview First 10 Rows (Raw)] ---")
        print(df.head(10))

        print("")
        print("--- [BENCHMARK 2: Machine Learning Preprocessing] ---")
        start_time = time.time()

        # 1. Label Encode categorical features
        label_columns = ['user_gender', 'country', 'ad_platform', 'ad_type', 'time_of_day']
        label_encoders = {}
        
        for col in label_columns:
            le = LabelEncoder()
            # To mirror the Pascal code closely, we'll replace inline or create new suffix "_class"
            new_col_name = col.split('_')[-1] + '_class' if '_' in col else col + '_class'
            if col == 'user_gender': new_col_name = 'gender_class'
            if col == 'time_of_day': new_col_name = 'time_class'
            
            df[new_col_name] = le.fit_transform(df[col])
            # Drop the original categorical column to match the final tensor structure
            df = df.drop(columns=[col]) 
            label_encoders[col] = le

        # 2. Normalize numeric variables (Z-Score)
        numeric_columns = ['total_budget', 'user_age', 'duration_days']
        scaler = StandardScaler()
        
        for col in numeric_columns:
            df[col] = scaler.fit_transform(df[[col]])

        end_time = time.time()
        print(f"Preprocessing (Label Encoding & Z-Score) completed in {int((end_time - start_time) * 1000)} ms.")

        print("")
        print("--- [Preview First 10 Rows (Processed)] ---")
        print(df.head(10))

        print("")
        print("--- [BENCHMARK 3: Data Shuffling and Splitting] ---")
        start_time = time.time()

        # Split logic
        # In Pandas/Scikit, this is typically done via train_test_split which handles shuffling
        df_train, df_val = train_test_split(df, test_size=0.20, random_state=42, shuffle=True)

        end_time = time.time()
        print(f"Shuffled and Split into 80% Training / 20% Validation in {int((end_time - start_time) * 1000)} ms.")
        print(f"Training Rows: {len(df_train)}, Validation Rows: {len(df_val)}")

        print("")
        print("--- [BENCHMARK 4: GPU Tensor Batch Extraction] ---")
        
        # Prepare target and features list to match Pascal implementation mapping
        feature_cols = ['user_age', 'total_budget', 'duration_days', 'gender_class', 'country_class', 'platform_class', 'type_class', 'time_class']
        target_col = 'is_purchase'
        
        # Check for CUDA to mirror the Pascal behavior
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        try:
            start_time = time.time()
            # Take a batch of 128
            batch_df = df_train.iloc[0:128]
            
            # Convert to PyTorch Tensors
            X_batch_np = batch_df[feature_cols].values
            y_batch_np = batch_df[target_col].values

            # PyTorch tensors default to float32 for features, int64 for targets if derived from pandas
            # Transposing to match the `[NumCols x BatchSize]` structure of TDeviceMatrix requested by pascal 
            X_tensor = torch.tensor(X_batch_np, dtype=torch.float32).T.to(device)
            y_tensor = torch.tensor(y_batch_np, dtype=torch.float32).unsqueeze(0).to(device) # unsqueeze to make it [1 x BatchSize]
            
            end_time = time.time()

            print(f"Extracted [BatchSize=128] Tensor and moved to {device} in {int((end_time - start_time) * 1000)} ms.")
            print(f" - Features Matrix: [{X_tensor.shape[0]} cols x {X_tensor.shape[1]} rows]")
            print(f" - Targets Matrix:  [{y_tensor.shape[0]} cols x {y_tensor.shape[1]} rows]")
            print("")
            print("Dataset is now fully prepared for PyTorch training pipeline!")

        except Exception as e:
             print("----------------------------------------------------------------")
             print("Note: Tensor Extraction Failed.")
             print(f"Exception Detail: {e}")
             print("----------------------------------------------------------------")


    except sqlite3.Error as e:
        print(f"SQLite Database Error: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        if 'conn' in locals() and conn:
            conn.close()

if __name__ == "__main__":
    main()

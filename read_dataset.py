#!/usr/bin/env python3
import pickle
import sys

def read_pickle_safely(file_path):
    """Read pickle file and display basic info"""
    print(f"Reading: {file_path}")

    try:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)

        print(f"Data type: {type(data)}")
        print(f"Data length: {len(data)}")
        print()

        # Check if it's a pandas DataFrame
        if hasattr(data, 'columns'):  # DataFrame
            print(f"DataFrame shape: {data.shape}")
            print(f"Columns: {list(data.columns)}")
            print()
            print("First 3 rows:")
            print(data.head(3))
            print()
            print("Column data types:")
            print(data.dtypes)
            print()

            # Show a few sample values from key columns
            for col in data.columns[:5]:  # First 5 columns
                print(f"\n=== Column: {col} ===")
                sample_values = data[col].head(3)
                for idx, val in sample_values.items():
                    if hasattr(val, '__len__') and not isinstance(val, str):
                        print(f"  Row {idx}: {type(val)} (length: {len(val)})")
                        # Show sample content
                        if isinstance(val, str):
                            print(f"    Content: {val[:100]}...")
                        elif hasattr(val, '__getitem__') and len(val) > 0:
                            sample = str(val[0])[:50] if isinstance(val, (list, tuple)) else str(val)[:50]
                            print(f"    Sample: {sample}")
                    else:
                        print(f"  Row {idx}: {str(val)[:100]}")
        else:
            # Show structure of first few items (for other data types)
            for i in range(min(3, len(data))):
                print(f"=== Item {i} ===")
                item = data[i]
                print(f"Type: {type(item)}")

                if isinstance(item, dict):
                    print(f"Keys: {list(item.keys())}")
                    # Show first few key-value pairs
                    for key, value in list(item.items())[:5]:
                        if hasattr(value, '__len__') and not isinstance(value, str):
                            print(f"  {key}: {type(value)} (length: {len(value)})")
                            # Show a sample if it's a list/array
                            if hasattr(value, '__getitem__') and len(value) > 0:
                                sample = value[0] if isinstance(value, (list, tuple)) else str(value)[:50]
                                print(f"    Sample: {sample}")
                        else:
                            print(f"  {key}: {str(value)[:100]}")
                elif isinstance(item, (list, tuple)):
                    print(f"Length: {len(item)}")
                    if len(item) > 0:
                        print(f"First element: {str(item[0])[:100]}")
                else:
                    print(f"Content: {str(item)[:200]}")
                print()

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # Read the csedm_dataset.pkl file
    file_path = "/data/YCH/related_data/csedm_dataset.pkl"
    read_pickle_safely(file_path)
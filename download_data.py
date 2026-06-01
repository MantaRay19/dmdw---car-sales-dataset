import urllib.request
import os

def download_dataset():
    urls = [
        "https://raw.githubusercontent.com/mk-gurucharan/Car-Price-Prediction-using-Random-Forest-Regression/master/car%20data.csv",
        "https://raw.githubusercontent.com/akanksha-r/Car-Price-Prediction/master/car%20data.csv",
        "https://raw.githubusercontent.com/yashyadav20/Car-Price-Prediction/master/car%20data.csv",
        "https://raw.githubusercontent.com/singh-rajat/Car-Price-Prediction/master/car%20data.csv",
        "https://raw.githubusercontent.com/srinivasav22/Machine-Learning-Program/main/car%20data.csv",
        "https://raw.githubusercontent.com/HarshKapadia2/car-details/main/data/car_details_v3.csv"
    ]
    output_filename = "car_data.csv"
    
    success = False
    for url in urls:
        print(f"Trying to download from: {url}")
        try:
            req = urllib.request.Request(
                url, 
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            )
            with urllib.request.urlopen(req) as response:
                content = response.read()
                with open(output_filename, 'wb') as f:
                    f.write(content)
            
            if os.path.exists(output_filename) and os.path.getsize(output_filename) > 1000:
                print(f"Successfully downloaded {output_filename} ({os.path.getsize(output_filename)} bytes).")
                success = True
                break
        except Exception as e:
            print(f"Failed to download from {url}. Error: {e}")
            
    if success:
        # Print first 5 lines of the downloaded file to verify
        with open(output_filename, 'r') as f:
            print("\nFirst 5 lines of downloaded data:")
            for _ in range(5):
                line = f.readline()
                if not line:
                    break
                print(line.strip())
    else:
        print("\nERROR: Could not download the dataset from any of the candidate URLs.")

if __name__ == "__main__":
    download_dataset()

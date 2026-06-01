import urllib.request
import json
import ssl

def find_and_download():
    # Bypass SSL verification if needed
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    
    # Query GitHub API to search for repositories named Car-Price-Prediction
    url = "https://api.github.com/search/repositories?q=Car-Price-Prediction+fork:false&sort=stars&order=desc"
    req = urllib.request.Request(
        url,
        headers={'User-Agent': 'Mozilla/5.0'}
    )
    
    try:
        print("Searching GitHub for 'Car-Price-Prediction' repositories...")
        with urllib.request.urlopen(req, context=ctx) as response:
            data = json.loads(response.read().decode())
            
        items = data.get('items', [])
        print(f"Found {len(items)} repositories. Trying to locate 'car data.csv' in them...")
        
        for item in items[:15]: # check top 15 repositories
            full_name = item['full_name']
            default_branch = item.get('default_branch', 'master')
            
            # Formulate potential raw URLs for 'car data.csv'
            # Note: space is represented as %20 or + in URL, usually %20
            raw_url = f"https://raw.githubusercontent.com/{full_name}/{default_branch}/car%20data.csv"
            
            print(f"Checking raw URL: {raw_url}")
            try:
                raw_req = urllib.request.Request(
                    raw_url,
                    headers={'User-Agent': 'Mozilla/5.0'}
                )
                with urllib.request.urlopen(raw_req, context=ctx) as raw_resp:
                    content = raw_resp.read(500).decode('utf-8')
                    # Verify headers match the 301-row dataset
                    if "Car_Name" in content and "Present_Price" in content:
                        print(f"-> FOUND MATCHING DATASET at {raw_url}!")
                        print(f"First 100 characters of headers: {content[:100].strip()}")
                        
                        # Download complete file
                        print("Downloading full dataset...")
                        full_content = urllib.request.urlopen(raw_req, context=ctx).read()
                        with open("car_data.csv", "wb") as f:
                            f.write(full_content)
                        print("Dataset successfully downloaded and saved as 'car_data.csv'!")
                        return True
            except Exception as e:
                pass
    except Exception as e:
        print(f"API Error: {e}")
        
    print("Could not find the 301-row dataset with Present_Price via GitHub API search.")
    return False

if __name__ == "__main__":
    find_and_download()

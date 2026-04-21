# scatterlabel/io/files.py
import json, os, numpy as np

def load_clicks(json_path):
    if os.path.exists(json_path):
        with open(json_path,'r') as f: return json.load(f)
    return []

def save_clicks(json_path, clicks):
    with open(json_path,'w') as f: json.dump(clicks, f, indent=2)
import shutil
import os

source_train = r'C:\Users\Dell\Downloads\train'
source_test = r'C:\Users\Dell\Downloads\test'
dest_dir = r'C:\Users\Dell\OneDrive\Desktop\ml project\emotion_detection\data'

dest_train = os.path.join(dest_dir, 'train')
dest_test = os.path.join(dest_dir, 'test')
dest_val = os.path.join(dest_dir, 'val')

print("Cleaning existing data...")
if os.path.exists(dest_dir):
    shutil.rmtree(dest_dir, ignore_errors=True)

os.makedirs(dest_train, exist_ok=True)
os.makedirs(dest_test, exist_ok=True)

print(f"Copying {source_train} to {dest_train}...")
shutil.copytree(source_train, dest_train, dirs_exist_ok=True)

print(f"Copying {source_test} to {dest_test}...")
shutil.copytree(source_test, dest_test, dirs_exist_ok=True)

print("Copy completed successfully!")

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Extract embeddings from street view images using pre-trained Urban2Vec model.
Supports single image, image directory, or list of image paths.

Usage:
    # Single image
    python extract_embedding.py --model path/to/model.tar --image path/to/image.png --output embedding.npy

    # Directory of images
    python extract_embedding.py --model path/to/model.tar --dir path/to/images/ --output embeddings.pickle

    # List of image paths from file
    python extract_embedding.py --model path/to/model.tar --list path/to/image_list.txt --output embeddings.npy
"""

from __future__ import print_function
from __future__ import division
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import datasets, models, transforms, utils
import torchvision.transforms.functional as TF

from tqdm import tqdm
import numpy as np
import json
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import skimage
import skimage.io
import skimage.transform
from PIL import Image
import time
import os
import sys
import argparse
from os.path import join, exists
import copy
import random
from collections import OrderedDict
from sklearn.metrics import r2_score

from mymodels.skip_gram import PlaceImageEmb, PlaceImageSkipGram

class SingleImageDataset(Dataset):
    """Dataset for a single image"""
    def __init__(self, image_path, transform):
        self.image_path = image_path
        self.transform = transform

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        image = Image.open(self.image_path)
        if not image.mode == 'RGB':
            image = image.convert('RGB')
        image = self.transform(image)
        return image, self.image_path

class ImageFolderDataset(Dataset):
    """Dataset for all images in a directory"""
    def __init__(self, image_dir, transform, extensions=('.png', '.jpg', '.jpeg')):
        self.image_dir = image_dir
        self.transform = transform
        self.image_paths = []

        for root, dirs, files in os.walk(image_dir):
            for file in files:
                if file.lower().endswith(extensions):
                    self.image_paths.append(os.path.join(root, file))

        self.image_paths.sort()

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path)
        if not image.mode == 'RGB':
            image = image.convert('RGB')
        image = self.transform(image)
        return image, img_path

class ImageListDataset(Dataset):
    """Dataset for a list of image paths from a file"""
    def __init__(self, list_file, transform):
        self.transform = transform
        with open(list_file, 'r') as f:
            self.image_paths = [line.strip() for line in f if line.strip()]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path)
        if not image.mode == 'RGB':
            image = image.convert('RGB')
        image = self.transform(image)
        return image, img_path

def load_model(model_path, embedding_dim=200, model_type='PlaceImageEmb', device=None):
    """Load pre-trained model from checkpoint"""
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Select model class
    if model_type == 'PlaceImageEmb':
        model_class = PlaceImageEmb
    elif model_type == 'PlaceImageSkipGram':
        model_class = PlaceImageSkipGram
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Create model
    model = model_class(embedding_dim=embedding_dim)
    model = model.to(device)

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    if model_path.endswith('.tar'):  # checkpoint dict
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            # Try to load directly (might be just state dict)
            model.load_state_dict(checkpoint)
    else:  # state dict file
        model.load_state_dict(checkpoint)

    print(f'Model loaded from: {model_path}')
    print(f'Model type: {model_type}, Embedding dimension: {embedding_dim}')

    return model, device

def extract_embeddings(model, dataloader, device):
    """Extract embeddings for all images in dataloader"""
    model.eval()
    embeddings = []
    image_paths = []

    with torch.no_grad():
        for images, paths in tqdm(dataloader, desc="Extracting embeddings"):
            images = images.to(device)
            outputs = model(images)
            embeddings.append(outputs.cpu().numpy())
            image_paths.extend(paths)

    embeddings = np.vstack(embeddings)
    return embeddings, image_paths

def main():
    parser = argparse.ArgumentParser(description='Extract Urban2Vec embeddings from street view images')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to pre-trained model checkpoint (.tar or .pth)')
    parser.add_argument('--image', type=str,
                       help='Path to single image file')
    parser.add_argument('--dir', type=str,
                       help='Path to directory containing images')
    parser.add_argument('--list', type=str,
                       help='Path to text file containing list of image paths')
    parser.add_argument('--output', type=str, required=True,
                       help='Output file path (.npy, .npz, or .pickle)')
    parser.add_argument('--embedding_dim', type=int, default=200,
                       help='Embedding dimension (default: 200)')
    parser.add_argument('--model_type', type=str, default='PlaceImageEmb',
                       choices=['PlaceImageEmb', 'PlaceImageSkipGram'],
                       help='Model type (default: PlaceImageEmb)')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for processing (default: 32)')
    parser.add_argument('--input_size', type=int, default=299,
                       help='Input image size (default: 299)')

    args = parser.parse_args()

    # Validate input arguments
    input_sources = sum([args.image is not None, args.dir is not None, args.list is not None])
    if input_sources != 1:
        parser.error("Please specify exactly one of --image, --dir, or --list")

    # Setup device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    model, device = load_model(args.model, args.embedding_dim, args.model_type, device)

    # Define image transformations
    transform = transforms.Compose([
        transforms.Resize(args.input_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    # Create dataset based on input type
    if args.image:
        print(f"Processing single image: {args.image}")
        dataset = SingleImageDataset(args.image, transform)
    elif args.dir:
        print(f"Processing directory: {args.dir}")
        dataset = ImageFolderDataset(args.dir, transform)
    elif args.list:
        print(f"Processing image list: {args.list}")
        dataset = ImageListDataset(args.list, transform)

    print(f"Found {len(dataset)} images")

    # Create dataloader
    dataloader = DataLoader(dataset, batch_size=args.batch_size,
                           shuffle=False, num_workers=4)

    # Extract embeddings
    embeddings, image_paths = extract_embeddings(model, dataloader, device)

    # Save results
    output_path = args.output
    if output_path.endswith('.npy'):
        np.save(output_path, embeddings)
        print(f"Embeddings saved to {output_path}")

        # Also save paths separately
        paths_file = output_path.replace('.npy', '_paths.txt')
        with open(paths_file, 'w') as f:
            for path in image_paths:
                f.write(f"{path}\n")
        print(f"Image paths saved to {paths_file}")

    elif output_path.endswith('.npz'):
        np.savez(output_path, embeddings=embeddings, image_paths=image_paths)
        print(f"Embeddings and paths saved to {output_path}")

    elif output_path.endswith('.pickle'):
        result = {
            'embeddings': embeddings,
            'image_paths': image_paths
        }
        with open(output_path, 'wb') as f:
            pickle.dump(result, f)
        print(f"Results saved to {output_path}")

    else:
        # Default to npy
        np.save(output_path, embeddings)
        print(f"Embeddings saved to {output_path}")

    # Print summary
    print(f"\nSummary:")
    print(f"  Number of images: {len(image_paths)}")
    print(f"  Embedding shape: {embeddings.shape}")
    print(f"  Embedding dimension: {embeddings.shape[1]}")

    return 0

if __name__ == '__main__':
    sys.exit(main())
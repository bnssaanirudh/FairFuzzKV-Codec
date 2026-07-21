import matplotlib.pyplot as plt
import os
from typing import List, Dict

def plot_distortion_vs_budget(results: List[Dict], output_dir: str):
    """
    Plots numerical KV distortion vs bit-budget for different baselines.
    results: list of dicts with keys: 'codec_name', 'bits_per_token', 'distortion'
    """
    plt.figure(figsize=(10, 6))
    
    # Group by codec
    codecs = set([r['codec_name'] for r in results])
    
    for codec in codecs:
        codec_results = [r for r in results if r['codec_name'] == codec]
        # Sort by bits_per_token
        codec_results.sort(key=lambda x: x['bits_per_token'])
        
        x = [r['bits_per_token'] for r in codec_results]
        y = [r['distortion'] for r in codec_results]
        
        plt.plot(x, y, marker='o', label=codec)
        
    plt.xlabel('Bits per Element')
    plt.ylabel('KV Distortion (MSE)')
    plt.title('KV Distortion vs Bit Budget')
    plt.legend()
    plt.grid(True)
    
    out_path = os.path.join(output_dir, 'distortion_vs_budget.png')
    plt.savefig(out_path)
    plt.close()
    return out_path

def plot_compression_ratio(results: List[Dict], output_dir: str):
    """
    Plots byte-level compression ratios.
    results: list of dicts with keys: 'codec_name', 'compression_ratio'
    """
    plt.figure(figsize=(8, 6))
    
    codecs = [r['codec_name'] for r in results]
    ratios = [r['compression_ratio'] for r in results]
    
    plt.bar(codecs, ratios, color='skyblue')
    plt.xlabel('Codec Baseline')
    plt.ylabel('Compression Ratio (Original Size / Serialized Size)')
    plt.title('Byte-level Compression Ratio')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    out_path = os.path.join(output_dir, 'compression_ratio.png')
    plt.savefig(out_path)
    plt.close()
    return out_path

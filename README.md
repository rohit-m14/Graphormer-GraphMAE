# Large-Scale Graph Transformers with Generative Pretraining

This repository contains a PyTorch Geometric implementation of a PhD-level GraphML project focused on scaling Graph Transformers. We implement a **Graphormer-style** model and pretrain it using a generative, self-supervised learning objective inspired by **GraphMAE**.

The goal is to learn powerful, transferable graph representations that can be fine-tuned for state-of-the-art performance on downstream tasks from the Open Graph Benchmark (OGB).

## 🏛️ Architecture

The pipeline is built on two core concepts:

1.  **Graphormer Encoder**: A powerful Graph Transformer architecture that enhances the standard attention mechanism with structural graph information. We incorporate key Graphormer ideas:
    * **Centrality Encoding**: Embedding the degree of each node to signify its importance.
    * **Spatial Encoding**: Encoding the shortest path distance between any two nodes, which is injected as a bias into the attention mechanism. This allows the model to understand the graph's topology.

2.  **GraphMAE Pretraining**: We use a generative pretraining strategy to teach the model meaningful graph structure. The process is as follows:
    * **Masking**: A significant portion of nodes in the input graph are randomly selected, and their features are masked (replaced with a special `[MASK]` token).
    * **Encoding**: The corrupted graph is passed through the Graphormer encoder to produce rich node representations.
    * **Reconstruction**: A simple MLP decoder attempts to reconstruct the original features of the masked nodes from their encoded representations.

By learning to reconstruct masked information, the encoder is forced to understand the context provided by the surrounding graph structure, leading to powerful and robust representations.



## ✨ Key Innovations & Novelty

* **Scalable Transformer**: Implements a Graph Transformer with encodings designed for graph data.
* **Generative Self-Supervision**: Uses the state-of-the-art GraphMAE objective, which has proven highly effective for pretraining.
* **OGB Focused**: Designed for the challenging OGB datasets, with a clear path to scale from medium-sized graphs (`ogbn-arxiv`) to large-scale ones (`MAG240M`).
* **Modular Codebase**: Easily extendable for research into novel positional encodings, attention mechanisms, or pretraining strategies.

## 🚀 Setup and Installation

**1. Clone the repository:**
```bash
git clone [https://github.com/your-username/Graphormer-GraphMAE.git](https://github.com/your-username/Graphormer-GraphMAE.git)
cd Graphormer-GraphMAE
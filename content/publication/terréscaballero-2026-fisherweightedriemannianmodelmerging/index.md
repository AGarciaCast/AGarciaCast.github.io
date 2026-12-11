---
title: Fisher-Weighted Riemannian Model Merging for Orthogonal Finetuning
authors:
- Eduardo Terrés-Caballero
- Alejandro García-Castellanos
date: '2026-01-01'
publishDate: '2026-12-11T08:41:10.305610Z'
publication_types:
- manuscript

abstract: Model merging combines several finetuned experts into a single set of weights, but most merging methods assume a Euclidean weight space. In Orthogonal Finetuning (OFT), adapters lie on the Riemannian manifold SO(n), calling for the need of geometrically principled merging methods that give a full geometric treatment to tasks. In this work, we generalize a framework that allows for deriving well-known Euclidean merge rules to when model weights naturally belong to a Riemannian manifold, leading to the notion of tangent space task vectors. We present two derivations of the framework, expanding the stationarity conditions around the finetuned and around the pretrained weights, and replace the Hessians by diagonal empirical Fisher Information Matrices (FIM) of the autoregressive next-token-prediction losses. The resulting merging rules generalize their Euclidean counterparts and recover a simple Lie algebra average when all tasks share the same isotropic curvature. We release 24 OFT finetunes covering twelve generative tasks on Llama 3.1 8B and Qwen 2.5 3B and verify that they live in the same convex normal neighborhood and that the finetuned and pretrained weights are geodesically mode-connected. Finally, the experiments find that the diagonal Riemannian version of Fisher merging achieves the best average performance, driven by a few sensitive tasks, against five baselines on both backbones and remains stable as we progressively incorporate more tasks to the merge as compared to assuming isotropic task curvature

url_pdf: 'https://arxiv.org/pdf/2612.09279'
url_code: 'https://github.com/EduardoTerres/RiemannianFisherModelMerging'
url_dataset: ''
url_poster: 'poster_a1.pdf'
url_project: ''
url_slides: ''
url_source: ''
url_video: ''

featured: false
---

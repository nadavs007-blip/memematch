# MemeMatch: Meme Template Recommender

🎓 **Academic project** – Introduction to Data Science, Reichman University

**Live demo:** [huggingface.co/spaces/nadavsaar/memematch](https://huggingface.co/spaces/nadavsaar/memematch) (includes the presentation video)

MemeMatch recommends meme templates in two ways:
1. **Upload a meme image** → the top 3 visually similar templates
2. **Describe a meme in words** → the top 3 matching meme images

## How it works

- **Data:** the [Leonardo6/memecap](https://huggingface.co/datasets/Leonardo6/memecap) dataset (~5,800 memes).
- **Embeddings:** [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) embeds images and text into the same vector space, so one index supports both image search and text search.
- **Image search** uses a hybrid score: CLIP similarity (0.60) + perceptual-hash similarity (0.35) + layout/aspect-ratio similarity (0.05). Results are labeled `strong_template_match` or `fallback_best_available`.
- **Text search:** text → CLIP text embedding → cosine similarity against the image embeddings → top 3.
- **Embedding analysis:** PCA to 2D, plus K-Means clustering to explore the embedding space.

## Files

| File | What it is |
|---|---|
| `app.py` | Gradio app |
| `memematch_notebook.ipynb` | Full notebook: embeddings, hashing, PCA/K-Means, evaluation |
| `image_embeddings.npy`, `image_indices.npy` | Precomputed CLIP image embeddings |
| `image_*hashes.txt`, `layout_features.csv`, `meme_metadata.csv` | Precomputed hashes, layout features and metadata |

## Limitations

Some templates appear only once or twice in the dataset, and CLIP captures broad visual similarity rather than exact template identity. The app shows when a result is a fallback instead of presenting it as a perfect match.

## Tech

Python · CLIP (Hugging Face Transformers) · NumPy · pandas · scikit-learn · imagehash · Gradio

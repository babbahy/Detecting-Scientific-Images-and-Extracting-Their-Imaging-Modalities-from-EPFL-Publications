[← README](../README.md)

# Dashboard

We chose fine-tuned SigLIP 2 with BGE for the search application after comparing test results. The dashboard lets researchers browse 34,305 figures from 4,973 papers by lab, year and technique. The collection is for search only.

- **Labels:** each figure is shown with the label our model gave it: scientific image or not and, for a scientific image, its techniques.
- **Gallery:** opens any figure with all its details (full image, caption, citing sentences, every technique score, paper and Infoscience link).
- **Lab × technique map:** the number of scientific images for every technique and lab, with totals; a click on a cell opens its figures.
- **Totals** at the top count the figures in the corpus, the scientific images and the figures matching the filters, with their papers and labs.
- **Sidebar:** filters by model label, technique, lab, year and text and, for the figures of our dataset, by their dataset label: mixed figures and figures where the model and the dataset disagree.
- **Cutoffs:** a slider sets the confidence for scientific-or-not (default 0.331); techniques are assigned from a score of 0.60.

Search quality across the collection has not been evaluated.

## Open it

The scores are already computed in `data/corpus/`, delivered in `dashboard.zip` (see [Setup](../README.md#setup)):

```sh
streamlit run src/dashboard.py
```

To score a new collection, follow the [Full pipeline](pipeline.md). The distributed snapshot includes up to ten figures per paper. The pipeline processes all eligible figures, so a new run can yield different counts.

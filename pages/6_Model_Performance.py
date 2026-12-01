"""Page 6 — Model comparison, evaluation curves, explainability and error analysis."""

import pandas as pd
import streamlit as st

from src.error_analysis import load_error_report
from src.evaluate_model import (
    comparison_table,
    plot_confusion_matrix,
    plot_roc_pr_curves,
    plot_threshold_tradeoff,
)
from src.explainability import load_feature_importance, plot_global_importance, shap_summary
from src.ui import get_evaluation, get_metadata, kpi_card, note, plot, section_header

st.markdown(
    '<div class="app-header"><h1>Model Performance</h1>'
    '<p>Honest evaluation on the untouched test partition, plus what drives the selected model.</p></div>',
    unsafe_allow_html=True,
)

metadata = get_metadata()
evaluation = get_evaluation()

a, b, c, d, e, f = st.columns(6)
with a:
    kpi_card("ROC-AUC", f"{evaluation['roc_auc']:.3f}", "Threshold-independent ranking quality")
with b:
    kpi_card("F1", f"{evaluation['f1']:.3f}", "Balance of precision and recall")
with c:
    kpi_card("Precision", f"{evaluation['precision']:.3f}", "Share of flagged customers who actually churned")
with d:
    kpi_card("Recall", f"{evaluation['recall']:.3f}", "Share of actual churners found")
with e:
    kpi_card("Accuracy", f"{evaluation['accuracy']:.3f}", "Shown for context only under class imbalance")
with f:
    kpi_card("Avg precision", f"{evaluation['average_precision']:.3f}", "Area under the precision-recall curve")

section_header(
    f"Selected model: {metadata['selected_model']}",
    f"Decision threshold {metadata['threshold']:.3f} — {metadata['threshold_rule']}",
)
st.info(metadata["selection_rationale"])
st.caption(
    f"Split: {metadata['split']['train']:,} train / {metadata['split']['validation']:,} validation / "
    f"{metadata['split']['test']:,} test. Best parameters: {metadata['best_params']}"
)

section_header("Model comparison", "Validation-partition metrics after 5-fold stratified cross-validation on training data.")
st.dataframe(comparison_table(metadata["comparison"]), hide_index=True, width="stretch")

left, right = st.columns(2)
with left:
    plot(plot_confusion_matrix(evaluation["confusion_matrix"]))
with right:
    roc, pr = plot_roc_pr_curves(evaluation)
    plot(roc)
    plot(pr)

section_header("Threshold trade-off", "The operating point balances missed churners against unnecessary retention offers.")
plot(plot_threshold_tradeoff(pd.DataFrame(evaluation["threshold_sweep"])))

section_header("Global explainability", "Which attributes matter to the model overall.")
importance = load_feature_importance()
plot(plot_global_importance(importance))
shap_fig, message = shap_summary()
if shap_fig is not None:
    plot(shap_fig)
st.caption(message)
st.caption("Top drivers: " + ", ".join(importance.head(5)["feature"].tolist()))

section_header("Error analysis", "Where the model is wrong at the chosen threshold.")
errors = load_error_report()
st.dataframe(pd.DataFrame(errors["by_contract"]), hide_index=True, width="stretch")
st.dataframe(pd.DataFrame(errors["calibration_by_decile"]), hide_index=True, width="stretch")
st.caption(errors["interpretation"])

section_header("Illustrative cost scenario", "Assumption-based arithmetic on test-set counts — not a measured ROI.")
offer_cost = st.number_input("Assumed retention offer cost per flagged customer ($)", 0, 200, 15)
value_per_churner = st.number_input("Illustrative monthly value of one retained churner ($)", 0, 500, 100)
confusion = evaluation["confusion_matrix"]
(tn, fp), (fn, tp) = confusion[0], confusion[1]
flagged = tp + fp
st.write(
    f"At this threshold, {flagged:,} test customers would be flagged. "
    f"Assuming an offer were sent to all of them: contact cost ≈ **${flagged * offer_cost:,.0f}**. "
    f"The {tp:,} flagged customers who actually churned represent **${tp * value_per_churner:,.0f}** "
    "of monthly value at stake if all could be retained — an unrealistic upper bound."
)
note(
    "Treat the scenario as a budgeting aid only. The effectiveness of any retention offer must be "
    "measured with a controlled experiment; this model was not trained on treatment outcomes."
)

Protocol
========

The settings below are the defaults of :class:`zerochef.TrainConfig` and of the experiment
functions, and those of the paper.

Windows and labels
------------------

A video is a sequence of features, one every 2/3 s, each covering the 2 s of video that end at
its last frame. A window is labelled with the key-step in progress at its **last** frame, so
every decision at time *t* uses only video up to *t*; when two annotated segments overlap, the
shorter one wins, and a window outside every segment is background (class 0). All metrics are
computed on windows.

Folds
-----

Each subset is split into three folds of videos, stratified by recipe, with a fixed seed: every
model and every seed sees the same folds, and the folds of the union, restricted to one subset,
are those of its specialist. In each fold 20% of the training videos are kept for validation.

Training
--------

* Crops of 512 consecutive windows (shorter videos are padded and masked), 8 random crops per
  training video per epoch, batches of 16.
* Cross-entropy over the windows of the crops, no class weights. With the text head the logits
  are the cosine similarities between the refined features and the class embeddings, times the
  fixed temperature of EgoVideo (14.2857).
* AdamW, learning rate 4·10⁻⁴, weight decay 5·10⁻³, cosine schedule over 100 epochs.
* Early stopping on the validation Edit (with the causal mode filter), patience 20 epochs counted
  from the first epoch with a non-zero Edit; the weights of the best validation epoch are kept.

Temporal modules
----------------

==============  =================================================================================
Model           Configuration
==============  =================================================================================
xLSTM           4 blocks, hidden size 512, dropout 0.3
Mamba           4 blocks, hidden size 512, dropout 0.3 (state 16, convolution 4, expansion 2)
MiniROAD        1 GRU layer, hidden size 512, dropout 0.2
ProTAS-B        4 stages of 10 causal dilated layers, 64 channels, dropout 0.5, with the progress
                branch (APP) but without its loss and without the task graph
==============  =================================================================================

All four are causal. In ProTAS each stage after the first receives, instead of the class
probabilities of the previous stage, the predicted class embedding (the class embeddings weighted
by the predicted probabilities), so that the model does not depend on the number of classes.

Inference
---------

A test video is processed in chunks of 512 windows that overlap by half, and the probabilities of
the two chunks covering a window are averaged; every prediction still depends on past windows
only. The label of a window is the most probable class, background included. The causal mode
filter then replaces each label with the most frequent one among the current window and the four
preceding ones (:func:`zerochef.inference.decode`). Results are reported with and without it.

Metrics
-------

Frame accuracy over windows; Edit, the segmental edit score; F1@{10, 25, 50}, the F1 score of
key-step segments at IoU thresholds of 10%, 25% and 50%. Edit and F1 ignore background segments.
``seg_ratio`` is the number of predicted runs of identical labels over the number of ground-truth
runs, background included: above 1 the prediction is fragmented. Metrics are computed per video,
averaged over the test videos of each fold, then over the folds.

import math
import os
import pickle
import time
from multiprocessing.pool import ThreadPool

import numpy as np
# Although 'tf' is not directly used in this file, it's required by the
# TFNet class instance ('self') that calls these methods.
import tensorflow as tf

# --- Constants and Helper Functions ---

TRAIN_STATS_TEMPLATE = (
    'Training statistics: \n'
    '\tLearning rate : {}\n'
    '\tBatch size    : {}\n'
    '\tEpoch number  : {}\n'
    '\tBackup every  : {}'
)
POOL = ThreadPool()


def _save_ckpt(self, step, loss_profile):
    """Saves a training checkpoint and loss profile."""
    file_template = '{}-{}'
    model_name = self.meta['name']
    backup_dir = self.FLAGS.backup

    # Save the loss profile
    profile_name = file_template.format(model_name, step) + '.profile'
    profile_path = os.path.join(backup_dir, profile_name)
    # The linter might warn about the file type, but 'wb' is correct for pickle.
    with open(profile_path, 'wb') as profile_ckpt:
        pickle.dump(loss_profile, profile_ckpt)

    # Save the model checkpoint
    ckpt_name = file_template.format(model_name, step)
    ckpt_path = os.path.join(backup_dir, ckpt_name)
    self.say(f'Checkpoint at step {step}')
    self.saver.save(self.sess, ckpt_path)


# --- Core Methods (to be attached to TFNet class) ---

def train(self):
    """Runs the training loop for the model."""
    loss_ph = self.framework.placeholders
    loss_mva = None
    profile = []
    # Initialize ckpt and args to prevent reference-before-assignment if the loop is empty.
    ckpt = 0
    args = []

    batches = self.framework.shuffle()
    loss_op = self.framework.loss

    for i, (x_batch, datum) in enumerate(batches):
        if not i:
            self.say(TRAIN_STATS_TEMPLATE.format(
                self.FLAGS.lr, self.FLAGS.batch,
                self.FLAGS.epoch, self.FLAGS.save
            ))

        feed_dict = {loss_ph[key]: datum[key] for key in loss_ph}
        feed_dict[self.inp] = x_batch
        feed_dict.update(self.feed)

        fetches = [self.train_op, loss_op]
        if self.FLAGS.summary:
            fetches.append(self.summary_op)

        fetched = self.sess.run(fetches, feed_dict)
        loss = fetched[1]

        if loss_mva is None:
            loss_mva = loss
        loss_mva = 0.9 * loss_mva + 0.1 * loss
        step_now = self.FLAGS.load + i + 1

        if self.FLAGS.summary:
            self.writer.add_summary(fetched[2], step_now)

        form = 'step {} - loss {} - moving ave loss {}'
        self.say(form.format(step_now, loss, loss_mva))
        profile.append((loss, loss_mva))

        ckpt = (i + 1) % (self.FLAGS.save // self.FLAGS.batch)
        args = [step_now, profile]
        if not ckpt:
            _save_ckpt(self, *args)

    if ckpt:  # Save one last time if the loop finished mid-batch
        _save_ckpt(self, *args)


def return_predict(self, im):
    """Performs prediction on a single image and returns structured data."""
    assert isinstance(im, np.ndarray), 'Image is not a np.ndarray'
    h, w, _ = im.shape
    im = self.framework.resize_input(im)
    this_inp = np.expand_dims(im, 0)
    feed_dict = {self.inp: this_inp}

    out = self.sess.run(self.out, feed_dict)[0]
    boxes = self.framework.findboxes(out)
    threshold = self.FLAGS.threshold
    # PEP 8: Use lowercase with underscores for variable names.
    boxes_info = []
    for box in boxes:
        tmp_box = self.framework.process_box(box, h, w, threshold)
        if tmp_box is None:
            continue
        # 'topleft' and 'bottomright' are intentional keys, not typos.
        boxes_info.append({
            "label": tmp_box[4],
            "confidence": tmp_box[6],
            "topleft": {"x": tmp_box[0], "y": tmp_box[2]},
            "bottomright": {"x": tmp_box[1], "y": tmp_box[3]}
        })
    return boxes_info


def predict(self):
    """Performs prediction on a directory of images."""
    inp_path = self.FLAGS.imgdir
    all_inps = [i for i in os.listdir(inp_path) if self.framework.is_inp(i)]
    if not all_inps:
        exit(f'Error: Failed to find any images in {inp_path}.')

    batch_size = min(self.FLAGS.batch, len(all_inps))
    n_batch = int(math.ceil(len(all_inps) / batch_size))

    for j in range(n_batch):
        from_idx = j * batch_size
        to_idx = min(from_idx + batch_size, len(all_inps))
        this_batch_paths = [os.path.join(inp_path, all_inps[i]) for i in range(from_idx, to_idx)]

        # Preprocess images in parallel.
        inp_feed = POOL.map(
            lambda p: np.expand_dims(self.framework.preprocess(p), 0),
            this_batch_paths
        )

        # Feed to the net.
        feed_dict = {self.inp: np.concatenate(inp_feed, 0)}
        self.say(f'Forwarding {len(inp_feed)} inputs ...')
        start = time.time()
        out = self.sess.run(self.out, feed_dict)
        last = time.time() - start
        self.say(f'Total time = {last:.3f}s / {len(inp_feed)} inps = {len(inp_feed) / last:.2f} ips')

        # Post-process results in parallel.
        # Corrected hyphenation for "Post-processing".
        self.say(f'Post-processing {len(inp_feed)} inputs ...')
        start = time.time()

        def process_single(p):
            i, prediction = p
            self.framework.postprocess(prediction, this_batch_paths[i])

        POOL.map(process_single, enumerate(out))
        last = time.time() - start
        self.say(f'Total time = {last:.3f}s / {len(inp_feed)} inps = {len(inp_feed) / last:.2f} ips')

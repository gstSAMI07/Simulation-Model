"""
TFNet secondary (helper) methods for the main class.
"""
import os
import sys
import cv2
import tensorflow as tf
from time import time as timer
from ..utils.loader import create_loader

OLD_GRAPH_MSG = 'Resolving old graph def {} (no guarantee)'

# --- Core Methods (to be attached to TFNet class) ---

def build_train_op(self):
    """Builds the training operation for the model."""
    self.framework.loss(self.out)
    self.say(f"Building {self.meta['model']} train op")

    optimizer_class = self._TRAINER[self.FLAGS.trainer]
    optimizer = optimizer_class(self.FLAGS.lr)

    gradients = optimizer.compute_gradients(self.framework.loss)
    self.train_op = optimizer.apply_gradients(gradients)

def load_from_ckpt(self):
    """Loads model weights from a checkpoint file."""
    if self.FLAGS.load < 0:  # Load the latest checkpoint
        try:
            with open(os.path.join(self.FLAGS.backup, 'checkpoint'), 'r') as f:
                # Corrected typo from "lastest" to "latest".
                latest_ckpt_info = f.readlines()[-1].strip()
                load_point_name = latest_ckpt_info.split(' ')[1].strip('"')
                load_point_num = load_point_name.split('-')[-1]
                self.FLAGS.load = int(load_point_num)
        except (IOError, IndexError) as e:
            self.say(f"ERROR: Could not read latest checkpoint file: {e}")
            return

    load_point = os.path.join(self.FLAGS.backup, f"{self.meta['name']}-{self.FLAGS.load}")
    self.say(f'Loading from {load_point}')
    try:
        self.saver.restore(self.sess, load_point)
    # Use a specific exception to avoid catching unintended errors.
    except Exception as e:
        self.say(f"ERROR: Failed to restore checkpoint. {e}")
        load_old_graph(self, load_point)

def say(self, *msgs):
    """Prints messages to the console if verbalise is enabled."""
    if not self.FLAGS.verbalise:
        return
    for msg in msgs:
        if msg is not None:
            print(msg)

def load_old_graph(self, ckpt):
    """Attempts to load weights from an older, incompatible graph."""
    ckpt_loader = create_loader(ckpt)
    self.say(OLD_GRAPH_MSG.format(ckpt))

    for var in tf.global_variables():
        name = var.name.split(':')[0]
        args = [name, var.get_shape()]
        val = ckpt_loader(args)
        assert val is not None, f'Cannot find and load {var.name}'

        plh = tf.placeholder(tf.float32, val.shape)
        op = tf.assign(var, plh)
        self.sess.run(op, {plh: val})

def _get_fps(self, frame):
    """Helper to calculate processing frames per second for a single frame."""
    start = timer()
    preprocessed = self.framework.preprocess(frame)
    feed_dict = {self.inp: [preprocessed]}
    net_out = self.sess.run(self.out, feed_dict)[0]
    # The 'processed' variable was unused and has been removed.
    self.framework.postprocess(net_out, frame, False)
    return timer() - start

def camera(self):
    """Runs a demo on a video file or live camera feed."""
    file_path = self.FLAGS.demo
    # PEP 8: Use lowercase with underscores for variable names.
    save_video = self.FLAGS.saveVideo
    # Initialize video_writer to prevent reference-before-assignment error.
    video_writer = None

    if file_path == 'camera':
        file_path = 0  # Use default camera
    else:
        assert os.path.isfile(file_path), f'File {file_path} does not exist'

    video_capture = cv2.VideoCapture(file_path)
    assert video_capture.isOpened(), 'Cannot capture source'

    if file_path == 0:  # Live camera feed
        self.say('Press [ESC] to quit demo')
        cv2.namedWindow('Camera', cv2.WINDOW_NORMAL)

    _, frame = video_capture.read()
    height, width, _ = frame.shape
    if file_path == 0:
        cv2.resizeWindow('Camera', width, height)

    if save_video:
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        fps = 1 / self._get_fps(frame) if file_path == 0 else round(video_capture.get(cv2.CAP_PROP_FPS))
        fps = max(fps, 1) # Ensure fps is at least 1
        video_writer = cv2.VideoWriter('video.avi', fourcc, fps, (width, height))

    buffer_inp, buffer_pre = [], []
    elapsed, start = 0, timer()

    while video_capture.isOpened():
        elapsed += 1
        ret, frame = video_capture.read()
        if not ret:
            print('\nEnd of Video')
            break

        buffer_inp.append(frame)
        buffer_pre.append(self.framework.preprocess(frame))

        if elapsed % self.FLAGS.queue == 0:
            feed_dict = {self.inp: buffer_pre}
            net_out = self.sess.run(self.out, feed_dict)

            for img, single_out in zip(buffer_inp, net_out):
                postprocessed = self.framework.postprocess(single_out, img, False)
                if save_video and video_writer:
                    video_writer.write(postprocessed)
                if file_path == 0:
                    cv2.imshow('Camera', postprocessed)

            buffer_inp, buffer_pre = [], []

        if elapsed % 5 == 0:
            sys.stdout.write(f'\r{elapsed / (timer() - start):.2f} FPS')
            sys.stdout.flush()

        if file_path == 0 and cv2.waitKey(1) == 27:
            break

    sys.stdout.write('\n')
    if save_video and video_writer:
        video_writer.release()
    video_capture.release()
    if file_path == 0:
        cv2.destroyAllWindows()

def to_darknet(self):
    """Converts the current TensorFlow model weights back to the darknet format."""
    darknet_ckpt = self.darknet
    with self.graph.as_default():
        for var in tf.global_variables():
            name = var.name.split(':')[0]
            var_name_parts = name.split('-')
            l_idx = int(var_name_parts[0])
            w_sig = var_name_parts[1].split('/')[-1]
            layer = darknet_ckpt.layers[l_idx]
            layer.w[w_sig] = var.eval(session=self.sess)

    for layer in darknet_ckpt.layers:
        layer.h = {ph: None for ph in layer.h}

    return darknet_ckpt

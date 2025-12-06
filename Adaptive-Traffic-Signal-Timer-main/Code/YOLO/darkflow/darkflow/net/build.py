import json
import os
import time
import tensorflow as tf
from ..dark.darknet import Darknet
from ..defaults import ArgHandler
from . import flow
from . import help
from .framework import create_framework
from .ops import HEADER, LINE, identity, op_create


class TFNet(object):
    """
    The main class for building and managing the TensorFlow graph for the model.
    """
    # A dictionary mapping trainer names to their TensorFlow optimizer classes.
    _TRAINER = {
        'rmsprop': tf.train.RMSPropOptimizer,
        'adadelta': tf.train.AdadeltaOptimizer,
        'adagrad': tf.train.AdagradOptimizer,
        'adagradDA': tf.train.AdagradDAOptimizer,
        'momentum': tf.train.MomentumOptimizer,
        'adam': tf.train.AdamOptimizer,
        'ftrl': tf.train.FtrlOptimizer,
        'sgd': tf.train.GradientDescentOptimizer
    }

    # --- Imported methods from helper modules ---
    _get_fps = staticmethod(help._get_fps)
    say = staticmethod(help.say)
    train = flow.train
    camera = help.camera
    predict = flow.predict
    return_predict = flow.return_predict
    to_darknet = help.to_darknet
    build_train_op = help.build_train_op
    load_from_ckpt = help.load_from_ckpt

    def __init__(self, flags, darknet=None):
        # Best practice: Initialize all instance attributes in the __init__ method.
        self.ntrain = 0
        self.graph = tf.Graph()
        self.framework = None
        self.meta = None
        self.darknet = None
        self.inp = None
        self.out = None
        self.top = None
        self.feed = {}
        self.summary_op = None
        self.writer = None
        self.sess = None
        self.saver = None

        # If flags are passed as a dict, convert them to an ArgHandler object.
        if isinstance(flags, dict):
            new_flags = ArgHandler()
            new_flags.set_defaults()
            new_flags.update(flags)
            flags = new_flags
        self.FLAGS = flags

        # If loading from a saved .pb and .meta file
        if self.FLAGS.pbLoad and self.FLAGS.metaLoad:
            self.say('\nLoading from .pb and .meta')
            with self.graph.as_default():
                self.build_from_pb()
            return

        # If not loading from pb, build from darknet config.
        if darknet is None:
            darknet = Darknet(self.FLAGS)

        self.darknet = darknet
        self.ntrain = len(self.darknet.layers)
        self.num_layer = len(self.darknet.layers)
        self.meta = self.darknet.meta
        self.framework = create_framework(self.meta, self.FLAGS)

        self.say('\nBuilding net ...')
        start = time.time()
        device_name = self.FLAGS.gpuName if self.FLAGS.gpu > 0.0 else None
        with tf.device(device_name):
            with self.graph.as_default():
                self.build_forward()
                self.setup_meta_ops()
        self.say(f'Finished in {time.time() - start:.2f}s\n')

    def build_from_pb(self):
        """Builds the graph from a saved Protocol Buffer (.pb) file."""
        with tf.gfile.GFile(self.FLAGS.pbLoad, "rb") as f:
            graph_def = tf.GraphDef()
            graph_def.ParseFromString(f.read())

        tf.import_graph_def(graph_def, name="")

        with open(self.FLAGS.metaLoad, 'r') as fp:
            self.meta = json.load(fp)
        self.framework = create_framework(self.meta, self.FLAGS)

        # Re-establish placeholder and output tensors.
        self.inp = self.graph.get_tensor_by_name('input:0')
        self.out = self.graph.get_tensor_by_name('output:0')
        self.setup_meta_ops()

    def build_forward(self):
        """Builds the forward pass of the neural network."""
        # Define input placeholder.
        inp_size = [None] + self.meta['inp_size']
        self.inp = tf.placeholder(tf.float32, inp_size, 'input')

        # Build the forward pass layer by layer.
        state = identity(self.inp)
        roof = self.num_layer - self.ntrain
        self.say(HEADER, LINE)
        for i, layer in enumerate(self.darknet.layers):
            scope = f'{i}-{layer.type}'
            with tf.variable_scope(scope):
                args = [layer, state, i, roof, self.feed]
                state = op_create(*args)
            mess = state.verbalise()
            self.say(mess)
        self.say(LINE)

        self.top = state
        self.out = tf.identity(state.out, name='output')

    def setup_meta_ops(self):
        """Sets up TensorFlow session, summary writers, and training operations."""
        cfg = tf.ConfigProto(
            allow_soft_placement=False,
            log_device_placement=False
        )

        utility = min(self.FLAGS.gpu, 1.0)
        if utility > 0.0:
            self.say(f'GPU mode with {utility:.1%} usage')
            cfg.gpu_options.per_process_gpu_memory_fraction = utility
            cfg.allow_soft_placement = True
        else:
            self.say('Running entirely on CPU')
            cfg.device_count['GPU'] = 0

        if self.FLAGS.train:
            self.build_train_op()

        if self.FLAGS.summary:
            self.summary_op = tf.summary.merge_all()
            self.writer = tf.summary.FileWriter(
                os.path.join(self.FLAGS.summary, 'train'), self.graph
            )

        self.sess = tf.Session(graph=self.graph, config=cfg)
        self.sess.run(tf.global_variables_initializer())

        if not self.ntrain:
            return

        self.saver = tf.train.Saver(
            tf.global_variables(), max_to_keep=self.FLAGS.keep
        )
        if self.FLAGS.load != 0:
            self.load_from_ckpt()

    def savepb(self):
        """Saves the model as a standalone .pb file for deployment."""
        darknet_pb = self.to_darknet()
        flags_pb = self.FLAGS
        flags_pb.verbalise = False
        flags_pb.train = False

        # Rebuild the graph in a new TFNet instance to make it constant.
        tfnet_pb = TFNet(flags_pb, darknet_pb)

        name = f"built_graph/{self.meta['name']}"
        os.makedirs(os.path.dirname(name), exist_ok=True)

        # Save metadata.
        with open(f'{name}.meta', 'w') as fp:
            json.dump(self.meta, fp)

        self.say(f'Saving const graph def to {name}.pb')
        graph_def = tfnet_pb.graph.as_graph_def()
        tf.train.write_graph(graph_def, './', f'{name}.pb', as_text=False)

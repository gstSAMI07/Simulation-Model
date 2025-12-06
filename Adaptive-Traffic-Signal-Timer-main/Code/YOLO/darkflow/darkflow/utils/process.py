"""
A script to parse Darknet's .cfg model configuration files.
"""
# The 'pickle' import was unused and has been removed.

def parse_cfg(model_path):
    """
    Reads a .cfg file to extract layer definitions and model metadata.

    Args:
        model_path (str): The path to the .cfg file.

    Returns:
        tuple: A tuple containing:
            - A list of layer dictionaries.
            - A dictionary of model metadata.
    """
    def _parse_line(line, i=1):
        return line.split('=')[i].strip()

    with open(model_path, 'rb') as f:
        lines = [line.decode() for line in f.readlines()]

    meta = {}
    layers = []
    layer_info = {}
    h, w, c = 0, 0, 0

    for line in lines:
        line = line.strip().split('#')[0]
        if not line:
            continue

        if '[' in line:
            if layer_info:
                if layer_info['type'] == '[net]':
                    # The linter's error on '.get' is a false positive;
                    # this is the correct way to access dictionary keys safely.
                    h = layer_info.get('height', 0)
                    w = layer_info.get('width', 0)
                    c = layer_info.get('channels', 0)
                    meta['net'] = layer_info
                else:
                    if layer_info['type'] == '[crop]':
                        h = layer_info.get('crop_height', h)
                        w = layer_info.get('crop_width', w)
                    layers.append(layer_info)
            layer_info = {'type': line}
        else:
            try:
                key, val_str = [s.strip() for s in line.split('=')]
                val = float(val_str)
                if val == int(val):
                    val = int(val)
                layer_info[key] = val
            except (ValueError, IndexError):
                key = _parse_line(line, 0)
                val = _parse_line(line, 1)
                layer_info[key] = val

    meta.update(layer_info)
    if 'anchors' in meta:
        # Explicitly convert to string to prevent '.split' error on non-string types.
        anchors_str = str(meta['anchors'])
        anchors = [float(x.strip()) for x in anchors_str.split(',')]
        meta['anchors'] = anchors

    meta['model'] = model_path
    meta['inp_size'] = [h, w, c]
    return layers, meta

def cfg_yielder(model_path, binary_path=None):
    """
    A generator that yields layer information for model construction.
    The 'binary_path' parameter is kept for signature consistency, though unused.
    """
    layers, meta = parse_cfg(model_path)
    yield meta

    h, w, c = meta['inp_size']
    l = w * h * c
    flat = False
    conv = '.conv.' in model_path

    for layer_idx, d in enumerate(layers):
        layer_type = d['type']

        if layer_type == '[crop]':
            yield ['crop', layer_idx]

        elif layer_type == '[convolutional]':
            n = d.get('filters', 1)
            size = d.get('size', 1)
            stride = d.get('stride', 1)
            pad = d.get('pad', 0)
            padding = size // 2 if pad else d.get('padding', 0)
            activation = d.get('activation', 'logistic')
            batch_norm = d.get('batch_normalize', 0) or conv

            yield ['convolutional', layer_idx, size, c, n, stride, padding, batch_norm, activation]
            if activation != 'linear':
                yield [activation, layer_idx]

            h = (h + 2 * padding - size) // stride + 1
            w = (w + 2 * padding - size) // stride + 1
            c = n
            l = w * h * c

        elif layer_type == '[maxpool]':
            stride = d.get('stride', 1)
            size = d.get('size', stride)
            padding = d.get('padding', (size - 1) // 2)

            yield ['maxpool', layer_idx, size, stride, padding]

            h = (h + 2 * padding) // stride
            w = (w + 2 * padding) // stride
            l = w * h * c

        elif layer_type == '[avgpool]':
            flat = True
            l = c
            yield ['avgpool', layer_idx]

        elif layer_type == '[connected]':
            if not flat:
                yield ['flatten', layer_idx]
                flat = True
            activation = d.get('activation', 'logistic')
            output_size = d['output']
            yield ['connected', layer_idx, l, output_size, activation]
            if activation != 'linear':
                yield [activation, layer_idx]
            l = output_size

        elif layer_type == '[route]':
            routes_str = d['layers']
            routes = [int(x.strip()) for x in str(routes_str).split(',')]
            routes = [layer_idx + r if r < 0 else r for r in routes]

            c = sum(layers[r]['_size'][2] for r in routes)
            h, w, _, _, _ = layers[routes[0]]['_size']

            yield ['route', layer_idx, routes]
            l = w * h * c

        else:
            print(f"Layer type {layer_type} not implemented. Exiting.")
            exit()

        d['_size'] = [h, w, c, l, flat]

    if not flat:
        meta['out_size'] = [h, w, c]
    else:
        meta['out_size'] = l

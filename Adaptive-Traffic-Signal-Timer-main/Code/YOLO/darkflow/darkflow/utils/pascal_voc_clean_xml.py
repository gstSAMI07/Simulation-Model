"""
A script to parse PASCAL VOC XML annotations.
"""

import os
import sys
import glob
import xml.etree.ElementTree as ET

def _pretty_print_stats(stats_dict):
    """Prints a dictionary in a readable format."""
    for item, count in stats_dict.items():
        print(f'{item}: {count}')

# PEP 8: Argument names should be lowercase.
def pascal_voc_clean_xml(ann_dir, pick, exclusive=False):
    """
    Parses all XML files in a directory, extracting object annotations.

    Args:
        ann_dir (str): The path to the directory containing XML annotations.
        pick (list): A list of object class names to extract.
        exclusive (bool): If True, only annotations with the exact classes
                          in 'pick' will be included.
    """
    print(f"Parsing for {pick} {'exclusively' * int(exclusive)}")

    dumps = []
    original_dir = os.getcwd()
    os.chdir(ann_dir)

    annotations = glob.glob('*.xml')
    total_files = len(annotations)

    for i, file in enumerate(annotations):
        # --- Progress Bar ---
        sys.stdout.write('\r')
        percentage = (i + 1) / total_files
        progress = int(percentage * 20)
        bar = f"[{'=' * progress}>{' ' * (19 - progress)}]"
        sys.stdout.write(f"{bar}{percentage:.0%}  {file}")
        sys.stdout.flush()

        # --- XML Parsing ---
        with open(file) as in_file:
            tree = ET.parse(in_file)
            root = tree.getroot()

            jpg_filename = str(root.find('filename').text)
            imsize = root.find('size')
            width = int(imsize.find('width').text)
            height = int(imsize.find('height').text)

            # PEP 8: Avoid shadowing built-in names like 'all'.
            all_objects = []

            for obj in root.iter('object'):
                name = obj.find('name').text
                if name not in pick:
                    continue

                # 'bndbox', 'xmin', etc. are correct for the VOC format, not typos.
                xmlbox = obj.find('bndbox')
                xmin = int(float(xmlbox.find('xmin').text))
                xmax = int(float(xmlbox.find('xmax').text))
                ymin = int(float(xmlbox.find('ymin').text))
                ymax = int(float(xmlbox.find('ymax').text))

                # The 'current' variable was being re-assigned immediately,
                # so its initial declaration was redundant.
                current_obj = [name, xmin, ymin, xmax, ymax]
                all_objects.append(current_obj)

            if all_objects: # Only add if objects of interest were found
                add = [jpg_filename, [width, height, all_objects]]
                dumps.append(add)

    # --- Gather Statistics ---
    stats = {}
    for dump in dumps:
        all_objects = dump[1][2]
        for current_obj in all_objects:
            class_name = current_obj[0]
            if class_name in pick:
                stats[class_name] = stats.get(class_name, 0) + 1

    print('\n\nStatistics:')
    _pretty_print_stats(stats)
    print(f'Dataset size: {len(dumps)}')

    os.chdir(original_dir)
    return dumps

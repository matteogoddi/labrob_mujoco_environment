"""Generate RViz visual links and joint kinematics from the running dual-G1 MJCF."""
import math
import hashlib
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET


def origin(parent, element):
    if 'quat' in element.attrib:
        w, x, y, z = map(float, element.get('quat').split())
        norm = math.sqrt(w*w + x*x + y*y + z*z)
        w, x, y, z = (u / norm for u in (w, x, y, z))
        rpy = (math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
               math.asin(max(-1., min(1., 2*(w*y-z*x)))),
               math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
        rpy = ' '.join(map(str, rpy))
    else:
        # The payload's optional arrow decorations rotate only about Z.
        rpy = element.get('euler', '0 0 0')
    ET.SubElement(parent, 'origin', xyz=element.get('pos', '0 0 0'), rpy=rpy)


def display_mesh(source, cache):
    # Visually simplify display meshes only. Kinematics and the simulation use
    # the original asset. A source change creates a new cache entry.
    if cache is None:
        return source
    from vtk import vtkDecimatePro, vtkSTLReader, vtkSTLWriter
    stat = source.stat()
    key = hashlib.sha256(f"{source}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:14]
    target = cache / f'{source.stem}-{key}.stl'
    if not target.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        reader = vtkSTLReader()
        reader.SetFileName(str(source))
        decimate = vtkDecimatePro()
        decimate.SetInputConnection(reader.GetOutputPort())
        decimate.SetTargetReduction(.87)
        decimate.PreserveTopologyOn()
        with tempfile.NamedTemporaryFile(dir=cache, suffix='.stl', delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            writer = vtkSTLWriter()
            writer.SetInputConnection(decimate.GetOutputPort())
            writer.SetFileName(str(tmp_path))
            writer.SetFileTypeToBinary()
            if writer.Write() != 1:
                raise RuntimeError(f'Could not generate RViz mesh for {source}')
            tmp_path.replace(target)
        finally:
            tmp_path.unlink(missing_ok=True)
    return target.resolve()


def make_models(scene, cache=None):
    scene = Path(scene).resolve()
    root = ET.parse(scene).getroot()
    meshdir = scene.parent / root.find('compiler').get('meshdir', '')
    meshes = {m.get('name'): display_mesh((meshdir / m.get('file')).resolve(), cache).as_uri()
              for m in root.findall('asset/mesh')}

    def add_link(urdf, body, parent=None):
        name = body.get('name')
        link = ET.SubElement(urdf, 'link', name=name)
        used = set()
        for geom in body.findall('geom'):
            mesh = geom.get('mesh')
            if mesh in used or (not mesh and geom.get('type') != 'box'):
                continue
            visual = ET.SubElement(link, 'visual')
            geometry = ET.SubElement(visual, 'geometry')
            if mesh:
                used.add(mesh)
                ET.SubElement(geometry, 'mesh', filename=meshes[mesh])
            else:
                size = [2*float(n) for n in geom.get('size').split()]
                ET.SubElement(geometry, 'box', size=' '.join(map(str, size)))
            origin(visual, geom)
            rgba = geom.get('rgba', '.55 .55 .55 1')
            material = ET.SubElement(visual, 'material', name='rgba_' + rgba.replace(' ', '_'))
            ET.SubElement(material, 'color', rgba=rgba)

        if parent:
            joints = body.findall('joint') or [None]
            for i, source in enumerate(joints):
                joint_name = source.get('name') if source is not None else name + '_fixed'
                kind = 'fixed' if source is None else (
                    'prismatic' if source.get('type') == 'slide' else 'revolute')
                # A passive two-axis mounting uses successive colocated hinges.
                child = name if i == len(joints)-1 else joint_name + '_frame'
                if child != name:
                    ET.SubElement(urdf, 'link', name=child)
                joint = ET.SubElement(urdf, 'joint', name=joint_name, type=kind)
                ET.SubElement(joint, 'parent', link=parent)
                ET.SubElement(joint, 'child', link=child)
                if i == 0:
                    origin(joint, body)
                if source is not None:
                    if any(float(v) != 0 for v in source.get('pos', '0 0 0').split()):
                        raise ValueError('Unsupported offset joint in dual scene: ' + joint_name)
                    ET.SubElement(joint, 'axis', xyz=source.get('axis', '0 0 1'))
                    low, high = source.get('range').split()
                    ET.SubElement(joint, 'limit', lower=low, upper=high, effort='1000', velocity='100')
                parent = child
        for child in body.findall('body'):
            add_link(urdf, child, name)

    result = []
    for name in ('r1_pelvis', 'r2_pelvis', 'carry_box'):
        urdf = ET.Element('robot', name=name)
        add_link(urdf, root.find(f'worldbody/body[@name="{name}"]'))
        result.append(ET.tostring(urdf, encoding='unicode'))
    return result

"""Build a post-hoc OOD reference profile; does not retrain or modify model.keras."""
import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
import cv2
from app.inference import classifier, CLASSES
from app.config import settings

def batches(items,n=16):
    for i in range(0,len(items),n): yield items[i:i+n]
def features(paths, model):
    vectors=[]
    for group in batches(paths):
        images=np.concatenate([classifier._image(p.read_bytes()) for p in group])
        vectors.append(model.predict(images,verbose=0))
    values=np.concatenate(vectors).astype(np.float32)
    return values/(np.linalg.norm(values,axis=1,keepdims=True)+1e-8)
def pixel_features(paths):
    values=[]
    for path in paths:
        image=classifier._image(path.read_bytes())[0]
        gray=cv2.cvtColor(image.astype(np.uint8),cv2.COLOR_RGB2GRAY)
        small=cv2.resize(gray,(40,40),interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        small=(small-small.mean())/(small.std()+1e-8)
        values.append(small/(np.linalg.norm(small)+1e-8))
    return np.asarray(values,dtype=np.float32)
def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--output',default=settings.safety_profile_path);p.add_argument('--per-class',type=int,default=60);args=p.parse_args()
    root=Path(args.dataset); classifier.load()
    if not classifier.ready: raise SystemExit(classifier.error)
    extractor=tf.keras.Model(classifier.model.inputs,classifier.model.get_layer('global_max_pooling2d').output)
    reference=[]; calibration=[]
    for label in CLASSES:
        train=list((root/'Training'/label).glob('*'))[:args.per_class]
        test=list((root/'Testing'/label).glob('*'))[:max(20,args.per_class//3)]
        reference.extend(train); calibration.extend(test)
    ref=features(reference,extractor); cal=features(calibration,extractor)
    ref_pixel=pixel_features(reference); cal_pixel=pixel_features(calibration)
    distances=1-np.max(cal@ref.T,axis=1)
    pixel_distances=1-np.max(cal_pixel@ref_pixel.T,axis=1)
    # Kept deliberately permissive for validated test images; reject only beyond the observed tail.
    threshold=float(np.quantile(distances,.995)+.02)
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    pixel_threshold=float(np.quantile(pixel_distances,.995)+.015)
    np.savez_compressed(output,features=ref,pixel_features=ref_pixel,distance_threshold=threshold,pixel_distance_threshold=pixel_threshold,calibration_max=float(distances.max()),references=len(ref))
    print(f'Wrote {output}: {len(ref)} references, feature threshold={threshold:.6f}, pixel threshold={pixel_threshold:.6f}')
if __name__=='__main__': main()

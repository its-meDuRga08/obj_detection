import argparse
from os import startfile
import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub

COCO_LABELS={
    1:"person",2:"bicycle",3:"car",4:"motorcycle",5:"airplane",6:"bus",7:"train",8:"truck",9:"boat",
    10:"traffic light",11:"fire hydrant",13:"stop sign",14:"parking meter",15:"bench ",16:"bird",
    17:"cat",18:"dog",19:"horse",20:"sheep",21:"cow",22:"elephant",23:"bear",24:"zebra",25:"giraffe",
    27:"backpack",28:"umbrella",31:"handbag",32:"tie",33:"suitcase",34:"frisbee",35:"skis",36:"snowboard",
    37:"sports ball",38:"kite",39:"baseball bat",40:"baseball glove",41:"skateboard",42:"surfboard",
    43:"tennis racket",44:"bottle",46:"wine glass",47:"cup",48:"fork",49:"knife",50:"spoon",51:"bowl",
    52:"banana",53:"apple",54:"sandwich",55:"orange",56:"broccoli",57:"carrot",58:"hotdog",60:"donut",
    61:"cake",62:"chair",63:"couch",64:"potted plant",65:"bed",67:"dining table",70:"toilet",72:"tv",
    73:"laptop",74:"mouse",75:"remote",76:"keyboard",77:"cellphone",78:"microwave",79:"oven",80:"toaster",
    81:"sink",82:"refrigerator",84:"book",85:"clock",86:"vase",87:"scisssor",88:"teddy bear",89:"hair drier",
    90:"toothbrush"
}
def load_model():
    print("loading model from Tensorflow hub(ssd_mobilenet_v2)....")
    model=hub.load("https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2")
    return model
def run_inference(detector,image_bgr):
    img_rgb=cv2.cvtColor(image_bgr,cv2.COLOR_BGR2RGB)
    input_tensor=tf.convert_to_tensor(img_rgb,dtype=tf.uint8)[tf.newaxis,...]
    outputs=detector(input_tensor)

    boxes=outputs["detection_boxes"][0].numpy()
    classes=outputs["detection_classes"][0].numpy().astype(np.int32)
    scores=outputs["detection_scores"][0].numpy()
    return boxes,classes,scores
def draw_detections(frame,boxes,classes,scores,conf_thresh=0.5):
    h,w=frame.shape[:2]
    count=0
    for box,cls,score in zip(boxes,classes,scores):
        if score<conf_thresh:
            continue
        y1,x1,y2,x2=box
        x1,y1,x2,y2=int(x1*w),int(y1*h),int(x2*w),int(y2*h)
        label=COCO_LABELS.get(cls,f"id:{cls}")
        caption=f"{label} {score*100:.1f}%"

        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,180,0),2)
        (tw,th),bl=cv2.getTextSize(caption,cv2.FONT_HERSHEY_SIMPLEX,0.6,2)
        y_text=max(0,y1-8)
        cv2.rectangle(frame,(x1,y_text - th -6),(x1+tw+4,y_text),(0,180,0),-1)
        cv2.putText(frame,caption,(x1 + 2 ,y_text-4),cv2.FONT_HERSHEY_SIMPLEX , 0.6,(255,255,255),2)
        count +=1
    return frame,count
def is_image_file(path:str) -> bool:
    ext = Path(path).suffix.lower()
    return ext in {".jpg",".jpeg",".png",".bmp",".webp"}
def is_video_file(path:str)->bool:
    ext=Path(path).suffix.lower()
    return ext in {".mp4",".avi",".mov",".mkv",".vmv"}
def process_stream(source, conf , save_out=None):
    detector = load_model()

    if source.isdigit():
        src=int(source)
    else:
        src=source
    
    if src==0 or isinstance(src,int):
        cap=cv2.VideoCapture(src)
    elif is_image_file(src):
        cap=None
        image=cv2.imread(src)
        if image is None:
            raise FileNotFoundError("Could not rad image: {src}")
    elif is_video_file(src):
        cap=cv2.VideoCapture(src)
    else:
        raise ValueError("Unsuported source . use webcam index (e.g. , 0) or path to image/video file.")
    
    writer =None
    if save_out and cap is not None:
        fourcc=cv2.VideaoWriter_fourcc(*"mp4v")
        fps=cap.get(cv2.CAP_PROP_FPS) or 30.0
        w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer=cv2.VideoWriter(save_out, fourcc, fps,(w,h))

    if cap is None :
        boxes ,classes ,scores=run_inference(detector,image)
        start=time.time()
        vis ,count=draw_detections(image.copy(),boxes,classes,scores,conf)
        end=time.time()
        fps=1.0 / max(end - start , 1e-6)
        cv2.putText(vis,f"Detections : {count} | ~{fps:.1f}FPS",(10,30),cv2.FONT_HERSHEY_SIMPLEX ,0.9,(20,220,20),2)
        #resize image to fit screen
        scale_percent=50
        width=int(vis.shape[1]* scale_percent/100)
        height=int(vis.shape[0]* scale_percent/100)
        resized=cv2.resize(vis,(width,height))
        cv2.imshow("SSD Detection",resized)
        print(f"Detections: {count}, approx FPS :{fps:.2f}")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return
    #video/webcam loop
    prev = time.time()
    fps_smooth=None
    while True:
        ret,frame =cap.read()
        if not ret:
            break
        t0=time.time()
        boxes,classes,scores=run_inference(detector,frame)
        frame,count=draw_detections(frame,boxes,classes,scores,conf)
        t1=time.time()
        fps=1.0/(t1-t0 + 1e-6)
        fps_smooth=fps if fps_smooth is None else(0.9 * fps_smooth + 0.1 * fps)

        cv2.putText(frame , f"Detections:{count}|{fps_smooth: .1f} FPS",
                    (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20,220,20),2)
        cv2.imshow("SSD Detection",frame)
        if writer:
            writer.write(frame)
        key=cv2.wait_Key(1)& 0xFF
        if key in (27,ord('q')):
            break

    cap.release()
    if writer :
        writer.release()
    cv2.destroyAllWindows()

def main():
    parser=argparse.ArgumentParser(description="Real-time object detection using SSD(TF Hub)")
    parser.add_argument("--source",default="0",
                        help="Webcam index (e.g. , 0) OR path to image/video file")
    parser.add_argument("--conf",type=float,default=0.5,help="Confidence threshold(0-1)")
    parser.add_argument("--save",type=str,default=None,help="Path to save output video (mp4)")
    args=parser.parse_args()
    process_stream(args.source,args.conf,args.save)

if __name__=="__main__":
    main()
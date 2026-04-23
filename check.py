import cv2
import time
from ultralytics import YOLO

#=======================================================
#Load YOLO MOdel
#========================================================
model = YOLO(r"C:\training\labelImg-master\best.pt")

#   Detection threshold
threshold=0.5

#=======================================
#start Webcam
cap=cv2.VideoCapture(0)

if not cap.isOpened():
    print("X Error: Cannot open webcam")
    exit()
    
#FPS calculation
prev_time= 0 
print("Press 'q' to exit")
#-=====================================
#main loop
#==========================================
while True:
    ret, frame = cap.read()

    if not ret:
        print("failed to grab frame")
        break
    #==================================================
    #YOLO Detection 
    #==================================================

    results = model(frame)[0]
    object_count= 0
    for result in results.boxes.data.tolist():
        x1,y1,x2,y2,score,class_id = result

        if score > threshold:
            object_count += 1
            label = results.names[int(class_id)]

            #Draw bounding box
            cv2.rectangle( frame,
                          (int(x1),int(y1)),
                          (int(x2),int(y2)),
                          (0,255,0),
                          3)
            
            #Draw label
            cv2.putText(frame,
                        f"{label} {score:.2f}",
                        (int(x1),int(y1)-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0,255,0),
                        2,
                        cv2.LINE_AA)
            print(label)
        #=======================================================
        #FPS calculation
        #======================================================
        current_time=time.time()
        fps=1 / (current_time - prev_time) if prev_time !=0 else 0
        prev_time = current_time
        #==================================================================
        #Display info on screen
         #==================================================================

        cv2.putText(frame,
                        f"fps : {int(fps)}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                         1,
                         (255,0,0),
                         2)
    #================================================================
    #show frame
    #================================================================

    cv2.imshow("Live Detection",frame)

    #press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
#================================================
#Cleanup
#===============================================
cap.release()
cv2.destroyAllWindows()
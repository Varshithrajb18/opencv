import cv2 as cv
def rescale(frame, scale=0.75):
    width=int(frame.shape[1]*scale)
    height=int(frame.shape[0]*scale)
    dimensions=(width, height)
    return cv.resize(frame, dimensions, interpolation=cv.INTER_AREA)
giyu=cv.imread("photos/shinchan.jpeg")
giyu=rescale(giyu)
giyu_cas=cv.Canny(giyu,125,175)
cv.imshow("Giyu",giyu_cas)
cv.waitKey(0)
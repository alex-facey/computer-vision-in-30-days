import streamlit as st
from tf_keras.models import load_model
from PIL import Image

from util import classify, set_background

set_background('./bgs/bg5.png')
# 1.set title
st.title('Pneumonia Classification')

# 2.set header
st.header('Please upload a chest X-ray image')

# 3.upload file
file = st.file_uploader('', type=['jpeg', 'jpg', 'png'])

# 4.load classifier
model = load_model('./model/pneumonia_classifier.h5')

# 5.load class names
with open('./model/labels.txt', 'r') as f:
    class_names = [a[:-1].split(' ')[1] for a in f.readlines()]
    f.close()

# 6.display image
if file is not None:
    image = Image.open(file).convert('RGB')
    st.image(image, use_container_width=True)

    # 7.classify image
    class_name, conf_score = classify(image, model, class_names)

    # 8.write classification
    st.write("## {}".format(class_name))
    st.write("### score: {}".format(conf_score))

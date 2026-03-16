import streamlit as st
import requests

def check_image_clothes():

    url = 'http://127.0.0.1:8000/predict_clothes'

    st.title('FASHION_MNIST')
    st.write('Сүрөттү жүктөңүз, модель аны таанууга аракет кылат')

    upload_file = st.file_uploader('Сүрөт тандаңыз',
                                   type=["png", "jpg", "jpeg"])

    if upload_file is not None:
        st.image(upload_file, caption='Жүктөлгөн сүрөт')

        if st.button('Проверка'):
            try:
                files = {
                    'file': (upload_file.name, upload_file.getvalue(), upload_file.type)
                }

                response = requests.post(url, files=files, timeout=10)

                if response.status_code == 200:
                    result = response.json()
                    pred = result.get('Answer')
                    st.success(f'Модель ойлойт, бул: {pred}')
                else:
                    st.error(f'Сервер катасы: {response.status_code}')
                    st.write(response.text)

            except requests.exceptions.ConnectionError:
                st.error('FastAPI сервери иштебей жатат (порт 8000)')
            except Exception as e:
                st.error(f'Ката: {e}')


if __name__ == "__main__":
    check_image_clothes()
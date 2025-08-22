<h5> First Step. </h5>
First of All we have to train rice detector that will detect that this image is rice leaf image or not. if this is an rice leaf image then go to the nect step. if not then show message.

<h6> Involved things: </h6>

=> Trained model by giving rice and non rice images
=> Trained model name saved by .h5 entention.

<h5> Second step.</h5>

=> Firstly we splits dataset according to its category dataset.
=> Then train model to train h5 model by using that dataset that was splited using splite_dataset.py.
=> Then evaluate model to evealutae the trained model to test images correctly.
=> And lastly app.py to rum application using Flask App.

During Second step if any file other then PNG JPG was uploaded then an message show to the user to upload correct form of image. and then analyes that image to predict result.

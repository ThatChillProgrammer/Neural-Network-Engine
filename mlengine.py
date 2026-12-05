import numpy as np

class Network:
    def __init__(self,layers,inputs,outputs,isNormal=False) -> None:
        self.isNormal = isNormal
        self.layers = layers
        self.inputs = inputs
        self.outputs = outputs
        self.learningRate=None
        self.X=np.array([])
        self.Y=np.array([])
        self.weights=[]
        self.bias=[]
        self.rand=np.random.default_rng()
    def __dataprep(self):
        self.X,self.Y = np.zeros((len(self.inputs),len(self.inputs[0]))),np.zeros((len(self.outputs),len(self.outputs[0])))
        try:
            self.X=np.array(self.inputs).transpose()
            self.Y = np.array(self.outputs).transpose()
        except: 
            print("==DATAPREP ERROR==\n====Check Data====")
            return 0
    def setLearningRate(self,rate):
        self.learningRate=rate
    def forwardProp(self,W,X,b):
        return np.matmul(W,X) + b
    def sigmoid(self,Z):
        return 1/(1+(np.e**(-Z)))
    def __layerError(self,Yprime):
        return Yprime-self.Y
    def __hiddenLayerError(self,w2,d2,a1):
        return np.multiply(np.matmul(w2.transpose(),d2),np.multiply(a1,1-a1))
    def __outputWeightGradient(self,D,A):
        DAT = np.matmul(D,A.transpose())
        return DAT*1/len(D[0])
    def __outputBiasGradient(self,D,A):
        DAT = np.matmul(D,A)
        return DAT*1/len(D[0])
    def __updateWB(self,n,nd,alpha):
        return n-alpha*nd
    def __averageCost(self,Yprime):
        try:
            Yprime = np.where(Yprime == 0, 10**(-7), Yprime)
            Yprime = np.where(Yprime == 1, 1-10**(-7), Yprime)
            self.Y = np.where(self.Y == 0, 10**(-7), self.Y)
            self.Y = np.where(self.Y == 1, 1-10**(-7), self.Y)
            L=-(self.Y*np.log(Yprime)+(1-self.Y)*np.log(1-Yprime))
            j = np.sum(L)
            return j/len(Yprime[0])
        except: 
            print("==LOG ERROR==")
            return 0
    def predict(self,inputs):
        output = np.array([])
        for i in range(len(self.layers)-1):
            if i==0:output = self.sigmoid(self.forwardProp(self.weights[i],inputs,self.bias[i]))
            else: output = self.sigmoid(self.forwardProp(self.weights[i],output,self.bias[i]))
        return output
    def softmax(self,output):
        return (np.e**output)/np.sum(np.e**output)
    def trainModel(self,epochs):
        try:
            oneN = np.array([[1 for i in range(len(self.Y[0]))]]).transpose()
            for rounds in range(epochs):
                allAs=[self.sigmoid(self.forwardProp(self.weights[0],self.X,self.bias[0]))]
                for i in range(1,len(self.layers)-1):
                    allAs.append(self.sigmoid(self.forwardProp(self.weights[i],allAs[i-1],self.bias[i])))
                print(f"{rounds}: ",self.__averageCost(allAs[-1]))
                d=self.__layerError(allAs[-1])
                dW,dB=[],[]
                for i in range(len(self.layers)-1):
                    if i!=len(allAs)-1:
                        dW.append(self.__outputWeightGradient(d,allAs[::-1][i+1]))
                        dB.append(self.__outputBiasGradient(d,oneN))
                        d=self.__hiddenLayerError(self.weights[::-1][i],d,allAs[::-1][i+1])
                    else:
                        dW.append(self.__outputWeightGradient(d,self.X))
                        dB.append(self.__outputBiasGradient(d,oneN))
                for i in range(len(self.weights)):
                    self.weights[i] = self.__updateWB(self.weights[i],dW[::-1][i],self.learningRate)
                    self.bias[i] = self.__updateWB(self.bias[i],dB[::-1][i],self.learningRate)
            return self.weights
        except:
            "==TRAINING ERROR=="
    def initializeParameters(self):
        self.weights,self.bias = [],[]
        for i in range(1,len(self.layers)):
            self.weights.append(self.rand.uniform(-1,1,size=(self.layers[i],self.layers[i-1])))
            self.bias.append(np.zeros((self.layers[i],1)))
        self.__dataprep()



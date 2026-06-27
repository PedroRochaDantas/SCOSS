import torch
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.nn import SGConv


class SGC(torch.nn.Module):
    def __init__(self, num_features, num_classes):
        super(SGC, self).__init__()
        self.conv1 = SGConv(num_features, num_classes, K=2, cached=True)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        return F.log_softmax(x, dim=1)


class GCNClassifier:
    def __init__(self, rks, pN, knn, lr, epoch, number_neighbors=40):

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.pK = number_neighbors
        self.pN = pN
        self.rks = rks
        self.pLR = lr  
        self.pNNeurons = 32  
        self.pNEpochs = epoch  
        self.knn = knn

    def prepare(self, test_index, train_index, features, labels):

        self.train_mask = [False] * self.pN
        self.val_mask = [False] * self.pN
        self.test_mask = [False] * self.pN

        for index in train_index:
            self.train_mask[index] = True
        for index in test_index:
            self.test_mask[index] = True

        self.train_mask = torch.tensor(self.train_mask)
        self.val_mask = torch.tensor(self.val_mask)
        self.test_mask = torch.tensor(self.test_mask)

        y = labels
        self.numberOfClasses = max(y) + 1
        self.y = torch.tensor(y).to(self.device)

        self.x = torch.tensor(features).to(self.device)
        self.pNFeatures = len(features[0])  

        self.create_graph()

    def create_graph(self):

        self.top_k = self.pK
        edge_index = []

        if self.knn == "knnr":
            refList = [[] for i in range(self.pN)]
            for img1 in range(len(self.rks)):
                for pos in range(self.top_k):
                    img2 = self.rks[img1][pos]
                    refList[img2].append(img1)
            edge_index = []
            for img1 in range(len(self.rks)):
                for pos in range(self.top_k):
                    img2 = self.rks[img1][pos]
                    if img2 in refList[img1]:
                        if self.train_mask[img1] and self.train_mask[img2]:
                            if self.y[img1] == self.y[img2]:
                                edge_index.append([img1, img2])
                        else:
                            edge_index.append([img1, img2])

        elif self.knn == "knn":
            for img1 in range(len(self.rks)):
                for pos in range(self.top_k):
                    img2 = self.rks[img1][pos]
                    if self.train_mask[img1] and self.train_mask[img2]:
                        if self.y[img1] == self.y[img2]:
                            edge_index.append([img1, img2])
                    else:
                        edge_index.append([img1, img2])


        edge_index = torch.tensor(edge_index)
        self.edge_index = edge_index.t().contiguous().to(self.device)

    def train_and_predict(self):
        data = Data(x=self.x.float(),             
                    edge_index=self.edge_index,   
                    y=self.y,                     
                    test_mask=self.test_mask,     
                    train_mask=self.train_mask,
                    val_mask=self.val_mask)
        
        data.train_mask = data.train_mask.to(self.device)
        data.val_mask   = data.val_mask.to(self.device)
        data.test_mask  = data.test_mask.to(self.device)

        model = SGC(self.pNFeatures, self.numberOfClasses).to(self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=self.pLR, weight_decay=5e-4)

        model.train()
        for epoch in range(self.pNEpochs):
            optimizer.zero_grad()
            out = model(data)
            data.y = torch.tensor(data.y, dtype=torch.long)  
            loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
            loss.backward()
            optimizer.step() 

        model.eval()
        _, pred = model(data).max(dim=1)  
        pred = torch.masked_select(pred, data.test_mask)  
        embeddings = model(data)  

        return embeddings, pred.tolist()

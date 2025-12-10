import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from rdkit import Chem
from rdkit.Chem import AllChem
import xgboost as xgb
import json
import warnings
warnings.filterwarnings('ignore')
class DrugResponsePredictor:

    # initialization:
    # cell_exp_path: CCLE_2369_EXP.csv
    # drug_smiles_path: Drug_smiles.csv
    # ic50_path: sorted_IC50... .csv file
    # random_state: seed, set to 42 so itll stay the same with each run
    def __init__(self, cell_exp_path, drug_smiles_path, ic50_path, random_state):
        # set seed
        self.random_state = random_state
        np.random.seed(random_state)

        # set up feature storage
        self.cell_features_dict = {}
        self.drug_features_dict = {}
        self.scaler = StandardScaler()

        # load data from paths
        self.cell_exp = pd.read_csv(cell_exp_path, index_col=0)
        self.drug_smiles = pd.read_csv(drug_smiles_path)
        self.ic50_data = pd.read_csv(ic50_path)

    # use magic (rdkit) to convert drug smiles to morgan fingerprint
    # this way we can convert the drug smiles to vectors of numbers which are easy to use for ML
    # the radius and n_bits parameters are important, but I don't know enough about chemistry
    # to have some justification for the set values, I just looked at the drug structures and
    # guessed, it works well enough
    # returns morgan fingerprint, which is an array of binary values
    def smiles_to_fingerprint(self, smiles, radius=2, n_bits=2048):
        # convert smiles to rdkit molecule object
        mol = Chem.MolFromSmiles(smiles)
        # convert smiles into morgan fingerprint and return
        # this function is deprecated but it works so I will change nothing
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        return np.array(fp)

    # standardize cell lines' gene expression data and store in dict
    # dict is kind of like hashmap so we can easily get gene expression
    # data with just the cell line ID
    def prepare_cell_features(self):

        # standardize the gene expression values
        cell_features = self.scaler.fit_transform(self.cell_exp.values)

        # set up dict that maps cell line ID to the standardized gene expressions
        # we do cell_line_ID -> index -> gene expressions here so that while
        # training the model we just do cell_line_ID -> gene expressions using the dict
        for idx, cell_id in enumerate(self.cell_exp.index):
            self.cell_features_dict[cell_id] = cell_features[idx]


    # convert all the drugs into their morgan fingerprint and store in a dict
    # n_bits=2048 seems to be standard, radius is usually 1 2 or 3, I chose 2 because its best for medium-size molecules
    def prepare_drug_features(self, radius, n_bits):

        # row = drug_name,CID,CanonicalSMILES,IsomericSMILES

        # iterrows is slow but we need (almost) the whole row of info for each drug
        # other than that its basically the same, creates a dict so we can get data
        # with just the name
        for _, row in self.drug_smiles.iterrows():
            drug_name = row['drug_name']
            smiles = row['CanonicalSMILES']
            mf = self.smiles_to_fingerprint(smiles, radius, n_bits)
            self.drug_features_dict[drug_name] = mf


    # combine cell and drug features into combined feature data for associated IC50 value
    def prep_features_for_samples(self, data_subset):
        X = []
        y = []

        # loop through all rows in the given data subset
        for _, row in data_subset.iterrows():
            # combine features
            cell_feat = self.cell_features_dict[row['DepMap_ID']]
            drug_feat = self.drug_features_dict[row['Drug name']]
            # update X and y
            X.append(np.concatenate([cell_feat, drug_feat]))
            y.append(row['IC50'])

        return np.array(X), np.array(y)

    # calculate evalutation metrics from a given prediction
    def evaluate_predictions(self, y_true, y_pred):
        mse = mean_squared_error(y_true, y_pred)
        return {
            'MAE': mean_absolute_error(y_true, y_pred),
            'MSE': mse,
            'RMSE': np.sqrt(mse)
        }


    # actually do the cross-validation process
    # the percentages are settable but 20% is the industry norm
    def run_cross_validation(self, n_folds, cell_blind_pct, drug_blind_pct, double_blind_pct):

        kf = KFold(n_splits=n_folds, shuffle=True, random_state=self.random_state)

        # set up results storage for each scenario
        # THIS NEEDS TO GO OUTSIDE THE FOLDING LOOP
        results = {
            'normal': [],
            'cell_blind': [],
            'drug_blind': [],
            'double_blind': []
        }

        # folding loop
        for fold_idx, (train_idx, test_idx) in enumerate(kf.split(self.ic50_data)):
            print(f"\nFOLD {fold_idx + 1}/{n_folds}")
            
            # train model with XGB GPU acceleration
            model = xgb.XGBRegressor(
                device='cuda', # tell it to use cuda GPU because I have one in my computer
                n_estimators=100,
                max_depth=8,
                learning_rate=0.1,
                random_state=self.random_state,
                n_jobs=-1
            )

            # create train/test split
            train_data = self.ic50_data.iloc[train_idx]
            test_data = self.ic50_data.iloc[test_idx]

            # prepare training data
            X_train, y_train= self.prep_features_for_samples(train_data)
            
            print(f"Training on GPU with {len(X_train)} samples")
            model.fit(X_train, y_train)

            # create the data splits (as shown in that one diagram) for 5 fold cross-val
            # returns a dict containing what data is marked for each set (normal, cell blind, drug blind, double blind)
            splits = {
                'normal': test_data
            }

            # cell-blind setup
            # select a random 20% of all unique cell lines to mask
            unique_test_cells = test_data['DepMap_ID'].unique()
            n_blind_cells = max(1, int(len(unique_test_cells) * cell_blind_pct))
            blind_cells = np.random.choice(unique_test_cells, n_blind_cells, replace=False)
            # create blind cell mask
            cellblind_mask = test_data['DepMap_ID'].isin(blind_cells)
            # grab all blind cell data
            in_cellblind = test_data[cellblind_mask]

            # drug-blind setup
            # select a random 20% of all unique drugs to mask
            unique_test_drugs = test_data['Drug name'].unique()
            n_blind_drugs = max(1, int(len(unique_test_drugs) * drug_blind_pct))
            blind_drugs = np.random.choice(unique_test_drugs, n_blind_drugs, replace=False)
            # create blind drug mask
            drugblind_mask = test_data['Drug name'].isin(blind_drugs)
            # grab all blind drug data
            in_drugblind = test_data[drugblind_mask]

            # double-blind setup
            # find out what isn't already in either of the existing masks
            remaining = test_data[~(cellblind_mask | drugblind_mask)]
            # from remaining data, select a random 20% to double-blind
            n_double = max(1, int(len(remaining) * double_blind_pct))

            # grab data for each split
            splits['cell_blind'] = in_cellblind
            splits['drug_blind'] = in_drugblind
            splits['double_blind'] = remaining.sample(n_double, random_state=self.random_state)

            

            # run eval loop on each scenario
            for scenario_name, scenario_data in splits.items():
                X_test, y_test = self.prep_features_for_samples(scenario_data)

                # run predictions and calculate eval metrics
                y_pred = model.predict(X_test)
                metrics = self.evaluate_predictions(y_test, y_pred)
                # update results for given scenario
                results[scenario_name].append(metrics)

                # print results
                print(f"  {scenario_name}: {len(X_test)} samples - MAE={metrics['MAE']:.4f}, RMSE={metrics['RMSE']:.4f}")

        # aggregate and display results
        self.display_results(results)

        return results


    # aggregate results to print them nicely
    def display_results(self, results):
        print("AGGREGATED RESULTS")

        # loop through all scenarios
        for scenario_name in ['normal', 'cell_blind', 'drug_blind', 'double_blind']:
            scenario_results = results[scenario_name]

            print(f"{scenario_name.upper()}:")
            # loop through all metrics
            for metric in ['MAE', 'MSE', 'RMSE']:
                # grab all vals for this metric
                metric_values_list = [result[metric] for result in scenario_results]
                # calc mean of vals
                mean_val = np.mean(metric_values_list)
                # calc std of vals
                std_val = np.std(metric_values_list)
                print(f"  {metric:5s}: {mean_val:5.4f} +- {std_val:5.4f}")
            print()


def main():
    # initialize model
    predictor = DrugResponsePredictor(
        # file paths are relative so you can just chuck the code into a folder with the data and run it
        cell_exp_path='./CCLE_2369_EXP.csv',
        drug_smiles_path='./drug_smiles.csv',
        ic50_path='./sorted_IC50_82833_580_170.csv',
        random_state=42
    )

    # prep features
    predictor.prepare_cell_features()
    predictor.prepare_drug_features(radius=2, n_bits=2048)

    # run 5 fold cross-validation with all the special things
    results = predictor.run_cross_validation(
        n_folds=5,
        cell_blind_pct=0.2,
        drug_blind_pct=0.2,
        double_blind_pct=0.2
    )

    # safe results to a file
    with open('results.json', 'w') as f:
        json.dump(results, f)

main()
import pandas as pd
import numpy as np


#V1.1

class TemperatureSimulation2D():
    
    """
    Computes time-dependent heatmaps using Crank-Nicholson algorithm utilizing constant time steps.

    INPUT:
    
    Tinner  - csv filename for temperature at inner surface / DataFrame 
    Touter  - csv filename for temperature at outer surface / DataFrame 
                csv-files or the DataFrame must have a an datetime-like index and a single column
                for temperatures
                
    the_map:     map of the wall, list. Characters in the map indicate the following:
                        u   outside  
                        s   inside
                        .   wood -- grains along the z-axis (vertically)
                        y   wood -- grains along the y-axis
                        x   wood -- grains along the x-axis

                Example
                the_map = [
                        "u....s",
                        "u....s",
                        "u....s"
                        ]

    dx -    width of each character in the map (mm)
    dtmins - length of time-step in minutes [default = 15]

    tdc -   thermal diffusion coefficient in wood perpedicular to the grains (mm^2/s)
            [default = 0.18]
    tdc_along - thermal diffusion coefficient along the grains [default = 0.40]
    verbose - print messages during calculation [default = False]
    delimiter = the delimiter charachter in the csv-files [default = "\t"]

    Methods: 

    compute_temperatureprofile: Computes the temperature distribution of the map.
                                Creates self.heatmaps, which is a matrix showing the 
                                temperature of each map point.   
                                
                                
    """


    def __init__(self, Tinner, Touter, the_map, dx:float, dtmins = 15, tdc=0.18, tdc_along=0.40, verbose=False, delimiter="\t"):
        self.the_map = the_map
        
        
        if isinstance(Tinner, str) and isinstance(Touter, str):
            Tinner, Touter = self.load_measured_datas(Tinner, Touter, delimiter=delimiter)
            self.interpolate_and_merge_measured_data(Tinner, Touter, dtmins)
        elif isinstance(Tinner, pd.DataFrame) and isinstance(Touter, pd.DataFrame):
            self.interpolate_and_merge_measured_data(Tinner, Touter, dtmins)
        else:
            raise Exception("Both Tinner and Touter have to be either .csv type files or DataFrames!")
        self.calc_Fo(tdc, tdc_along, dtmins, dx, verbose=verbose)
        self.verbose = verbose


    def calc_Fo(self, tdc, tdc_along, dtmins, dx, verbose=False):
        #Computers the Fourier number both along and perpedicular to grains
        self.Fo = {'perp': tdc * (dtmins*60) /dx**2, 'along': tdc_along*(dtmins*60)/dx**2}
        if verbose:
            print(f"Fo = {self.Fo['perp']:.2f}, Fo_along = {self.Fo['along']:.2f}")
        

    def compute_temperatureprofile(self):
        #Solves the temperature profiles for each timestep
        Tinner = self.TinnerTouter.iloc[:,0].to_numpy()
        Touter = self.TinnerTouter.iloc[:,1].to_numpy()
        heatmap = CrankNicholson2D(Touter = Touter, Tinner = Tinner, the_map=self.the_map, Fo = self.Fo, verbose=self.verbose)
        heatmap.solve_CN()
        self.heatmaps = heatmap.T.copy()


    def load_measured_datas(self, inner_temperature_file, outer_temperature_file, **kwargs):
        delimiter = kwargs.get('delimiter',"\t")
        Tinner = pd.read_csv(inner_temperature_file, index_col=0,usecols=[0,1],parse_dates=True, names=['date','Tinner'],header=0, delimiter=delimiter)
        Touter = pd.read_csv(outer_temperature_file, index_col=0,usecols=[0,1],parse_dates=True, names=['date','Touter'],header=0, delimiter=delimiter)
        return Tinner, Touter
       

    def interpolate_and_merge_measured_data(self, Tinner, Touter, dtmins):
        #make sure the index column is datetime object
        #try to convert if not
        if Tinner.index.dtype != "datetime64[ns]":
            Tinner.index = pd.to_datetime(Tinner.index)
        if Touter.index.dtype != "datetime64[ns]":
            Touter.index = pd.to_datetime(Touter.index)
            
        DT = f"{dtmins:d}min"
        Tinner_interp = Tinner.resample(DT).mean().interpolate(method='time')
        Touter_interp = Touter.resample(DT).mean().interpolate(method='time')

        self.TinnerTouter = pd.merge(Tinner_interp, Touter_interp, how='inner', on='date')
        self.datetime = self.TinnerTouter.index

    
    

##########################################


class CrankNicholson2D():
    """ 
    
    class CrankNicholson2D(Touter, Tinner, Fo, the_map)

    INPUTS:

    Touter: numpy.array, outer points temperature at each timestep
    
    Tinner: numpy.array, inner points temperature at each timestep

    Fo: Fourier numbers, dict: {'perp': perpendicular the grains
                               'along': along the grains
                               }

    the_map:     The maps of the wooden wall.

    theta:  default = 0.5,
            0   - Forward Euler
            0.5 - Crank-Nicholson
            1   - Backward Euler


    OUTPUT:

    self.T a list on matrices having the temperature distribution at each timestep.

    """


    def __init__(self, Touter, Tinner, Fo, the_map, theta = 0.5, verbose=False):
        self.the_map = the_map
        self.the_map_height = len(the_map)
        self.the_map_width = len(the_map[0])
        self.theta = theta
        self.Fo = Fo
        self.Tinner = Tinner
        self.Touter = Touter
        self.verbose = verbose
        self.generate_transfer_matrices()
        self.generate_initial_temperatureprofile()

    def xy_to_ind(self, x:int, y:int):
        #converts map coordinates (x,y) to matrix indeces
        return x + y*self.the_map_width

    def generate_transfer_matrices(self):
        #luo yhtälön 
        #The C-N method boils down to the matrix equation:
        # RHS @ T(n+1) = LHS @ T(n) 
        #where T(n+1) and T(n) are temperatures at steps n and n+1
        #Here we generate the matrices LHS and RHS
        
        
        if self.verbose:
            print("generating transfer matrices")
        N = self.the_map_height*self.the_map_width
        TH = self.theta
        RHS = np.zeros( (N,N) )
        LHS = np.zeros( (N,N) )
        Fo={".": {"x":self.Fo['perp'], "y":self.Fo['perp']},\
            "x": {"x":self.Fo['along'],"y":self.Fo['perp']},\
            "y": {"x":self.Fo['perp'], "y":self.Fo['along']}\
        }

        for iy,y in enumerate(self.the_map):
            for ix,x in enumerate(y):
                if x in ".xy":
                    if ix > 0:
                        RHS[self.xy_to_ind(ix,iy), self.xy_to_ind(ix,iy)] += -(1-TH)*Fo[x]['x']
                        RHS[self.xy_to_ind(ix,iy), self.xy_to_ind(ix-1,iy)] += (1-TH)*Fo[x]['x']
                        LHS[self.xy_to_ind(ix,iy), self.xy_to_ind(ix,iy)] += TH*Fo[x]['x']
                        LHS[self.xy_to_ind(ix,iy), self.xy_to_ind(ix-1,iy)] += -TH*Fo[x]['x']
                    if ix < self.the_map_width - 1:
                        RHS[self.xy_to_ind(ix,iy), self.xy_to_ind(ix,iy)] += -(1-TH)*Fo[x]['x']
                        RHS[self.xy_to_ind(ix,iy), self.xy_to_ind(ix+1,iy)] += (1-TH)*Fo[x]['x']
                        LHS[self.xy_to_ind(ix,iy), self.xy_to_ind(ix,iy)] += TH*Fo[x]['x']
                        LHS[self.xy_to_ind(ix,iy), self.xy_to_ind(ix+1,iy)] += -TH*Fo[x]['x']
                    if iy > 0:
                        RHS[self.xy_to_ind(ix,iy), self.xy_to_ind(ix,iy)] += -(1-TH)*Fo[x]['y']
                        RHS[self.xy_to_ind(ix,iy), self.xy_to_ind(ix,iy-1)] += (1-TH)*Fo[x]['y']
                        LHS[self.xy_to_ind(ix,iy), self.xy_to_ind(ix,iy)] += TH*Fo[x]['y']
                        LHS[self.xy_to_ind(ix,iy), self.xy_to_ind(ix,iy-1)] += -TH*Fo[x]['y']
                    if iy < self.the_map_height -1:
                        RHS[self.xy_to_ind(ix,iy), self.xy_to_ind(ix,iy)] += -(1-TH)*Fo[x]['y']
                        RHS[self.xy_to_ind(ix,iy), self.xy_to_ind(ix,iy+1)] += (1-TH)*Fo[x]['y']
                        LHS[self.xy_to_ind(ix,iy), self.xy_to_ind(ix,iy)] += TH*Fo[x]['y']
                        LHS[self.xy_to_ind(ix,iy), self.xy_to_ind(ix,iy+1)] += -TH*Fo[x]['y']
                RHS[self.xy_to_ind(ix,iy), self.xy_to_ind(ix,iy)] += 1
                LHS[self.xy_to_ind(ix,iy), self.xy_to_ind(ix,iy)] += 1

        self.LHS = LHS
        self.RHS = RHS



    def generate_initial_temperatureprofile(self, T0 = None):
        #Setting all wooden points to temperature T0 or if T0=None then to the average of inner and outer
        #temperatures
        if self.verbose:
            print("generating initial temperatureprofiles")
        N = self.the_map_height*self.the_map_width
        
        if T0 == None:
            #computing the average of inner and outer temperatures
            N_out = 0
            N_in = 0
            for row in self.the_map:
                N_in += row.count("s") 
                N_out += row.count("u")
            Tmean = (N_in*self.Tinner[0] + N_out*self.Touter[0])/(N_in + N_out)
        else:
            Tmean  = T0

        T = np.ones(N)*Tmean
        #saving indexes for outer and inner points
        self.inner_ind = []
        self.outer_ind = []
        for iy,y in enumerate(self.the_map):
            for ix,x in enumerate(y):
                if x == "s":
                    T[self.xy_to_ind(ix,iy)] = self.Tinner[0]
                    self.inner_ind.append(self.xy_to_ind(ix,iy))
                if x == "u":
                    T[self.xy_to_ind(ix,iy)] = self.Touter[0]
                    self.outer_ind.append(self.xy_to_ind(ix,iy))

        self.Tarray = T



    def solve_CN(self):
        if self.verbose:
            print("Computing the inverse of LHS")
        invLHS = np.linalg.inv(self.LHS)
        #First heatmap is the original
        Y = [self.Tarray.copy().reshape(self.the_map_height, self.the_map_width)]
        if self.verbose:
            print("Computing temperature distribution")
        #Then calculcate subsequent heatmaps
        for i, (Tinner, Touter) in enumerate(zip(self.Tinner[1:], self.Touter[1:])):
            for ind in self.inner_ind:
                self.Tarray[ind] = Tinner
            for ind in self.outer_ind:
                self.Tarray[ind] = Touter
            self.Tarray = np.matmul(invLHS, np.matmul(self.RHS, self.Tarray))
            Y.append(self.Tarray.copy().reshape(self.the_map_height, self.the_map_width))
            if self.verbose:
                print(f"\r{i / len(self.Tinner):.2f}",end="")
        if self.verbose:
            print("")
        self.T = Y



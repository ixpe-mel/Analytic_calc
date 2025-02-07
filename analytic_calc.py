import numpy as np

import scipy.fft as fft
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.optimize import curve_fit
import math
from stingray import Powerspectrum
from stingray import Lightcurve
from stingray import Crossspectrum
from stingray import AveragedCrossspectrum
from scipy.fft import fft, ifft










def Analytic_model_rms_phase(source_name,ixpe_event_file_DU1,
           ixpe_event_file_DU2,
           ixpe_event_file_DU3,ixpe_master_GTI,
           response_dir,v,v_dot,v_double_dot,t_0,fmin,fmax,Pmin,Pmax,phase_bin_num):
    
    # Assign IXPE min and max energy channels:
    #Pmin=51
    #Pmax=200
    
    #Upload master GTI file
    GTI_master=list(np.loadtxt(str(ixpe_master_GTI)))
    
    
    import sys
    sys.path.append('/home/c2032014/py_files')
    import powerspectrum as p
    import crossspectrum as c
    import master_GTI as g
    import concatenate_ixpe_fits as concat
    import spin_period_finder as spin
    import spin_phase_calculator as phase
    import Calculate_Stokes as stokes
    
    # Define the parameters
    mod_angle_bin_number = 20  # Number of modulation angle bins
    mod_angle_minimum = np.radians(-90)  # Minimum modulation angle in degrees
    mod_angle_maximum = np.radians(90)  # Maximum modulation angle in degrees

    modspace = np.linspace((mod_angle_minimum), (mod_angle_maximum), mod_angle_bin_number + 1)
    mod_angle_bin_list = [(modspace[i - 1], modspace[i]) for i in range(1, len(modspace))]
    mod_angle_bin_width=mod_angle_bin_list[1][1]-mod_angle_bin_list[1][0]
    mod_angle_bin_midpoint=np.array([np.mean(i) for i in mod_angle_bin_list])
    #print(mod_angle_bin_width)
    
    





        # Event file DU1
        
    with fits.open(ixpe_event_file_DU1) as hdu:
        EVENTS_DU1=hdu[1].data
        EVENTS_DU1=EVENTS_DU1[(Pmin<=EVENTS_DU1['PI']) & (EVENTS_DU1['PI']<= Pmax)]
        EVENTS_DU1=EVENTS_DU1[EVENTS_DU1['QUAL']==1]
       
        W_MOM_DU1=list(EVENTS_DU1['W_MOM'])
        PI_DU1=list(EVENTS_DU1['PI'])
        q_1=list(EVENTS_DU1['Q'])
        u_1=list(EVENTS_DU1['U'])
        print(len(u_1))
        TIMES_DU1=list(EVENTS_DU1['TIME'])
        print(len(TIMES_DU1))
        PHI_DU1=list(EVENTS_DU1['PHI'])
     #Using lc to filter events over gti

        lc_DU1 = Lightcurve(EVENTS_DU1['TIME'], [1]*len(EVENTS_DU1['TIME']) ,gti=GTI_master)
        lc_DU1.apply_gtis()
        filter_set_DU1=set(lc_DU1.time)
    
        events_1=[(index,value) for index,value in enumerate(EVENTS_DU1['TIME']) if value in filter_set_DU1]
        indicies_DU1=list([index for index, value in events_1])
        TIMES_DU1=[value for index,value in events_1]
        
        print(len(indicies_DU1))

        W_MOM_DU1=np.array([W_MOM_DU1[i] for i in indicies_DU1])
        PI_DU1=np.array([PI_DU1[i] for i in indicies_DU1])
        q_1=np.array([q_1[i] for i in indicies_DU1])
        u_1=np.array([u_1[i] for i in indicies_DU1])
        #TIMES_DU1=np.array([TIMES_DU1[i] for i in indicies_DU1])
        PHI_DU1=np.array([PHI_DU1[i] for i in indicies_DU1])
        #events=[x for x in EVENTS_DU1['TIME'] if x in filter_set]
  
    
        # Event file DU2
    
    with fits.open(ixpe_event_file_DU2) as hdu:
        EVENTS_DU2=hdu[1].data
        EVENTS_DU2=EVENTS_DU2[(Pmin<=EVENTS_DU2['PI']) & (EVENTS_DU2['PI']<= Pmax)]
        EVENTS_DU2=EVENTS_DU2[EVENTS_DU2['QUAL']==1]
        GTI_DU2=hdu[2].data
        
        W_MOM_DU2=EVENTS_DU2['W_MOM']
        PI_DU2=EVENTS_DU2['PI']
        q_2=EVENTS_DU2['Q']
        u_2=EVENTS_DU2['U']
        PHI_DU2=EVENTS_DU2['PHI']
        
        lc_DU2 =Lightcurve(EVENTS_DU2['TIME'], [1]*len(EVENTS_DU2['TIME']),gti=GTI_master)
        lc_DU2.apply_gtis()
        
        
      
        filter_set_DU2=set(lc_DU2.time)
    
    
        
        events_2=[(index,value) for index,value in enumerate(EVENTS_DU2['TIME']) if value in filter_set_DU2]
        indicies_DU2=list([index for index, value in events_2])
        TIMES_DU2=[value for index,value in events_2]
        
        W_MOM_DU2=np.array([W_MOM_DU2[i] for i in indicies_DU2])
        PI_DU2=np.array([PI_DU2[i] for i in indicies_DU2])
        q_2=np.array([q_2[i] for i in indicies_DU2])
        u_2=np.array([u_2[i] for i in indicies_DU2])
        #TIMES_DU2=np.array([TIMES_DU2[i] for i in indicies_DU2])
        PHI_DU2=np.array([PHI_DU2[i] for i in indicies_DU2])

        
        # Event file DU3
        
    with fits.open(ixpe_event_file_DU3) as hdu:
        EVENTS_DU3=hdu[1].data
        EVENTS_DU3=EVENTS_DU3[(Pmin<=EVENTS_DU3['PI']) & (EVENTS_DU3['PI']<= Pmax)]
        EVENTS_DU3=EVENTS_DU3[EVENTS_DU3['QUAL']==1]
        GTI_DU3=hdu[2].data
        
        W_MOM_DU3=EVENTS_DU3['W_MOM']
        PI_DU3=EVENTS_DU3['PI']
        q_3=EVENTS_DU3['Q']
        u_3=EVENTS_DU3['U']

        
                
        lc_DU3 =Lightcurve(EVENTS_DU3['TIME'], [1]*len(EVENTS_DU3['TIME']) ,gti=GTI_master)
        lc_DU3.apply_gtis()
        
        
      
        filter_set_DU3=set(lc_DU3.time)
    
    
        
        events_3=[(index,value) for index,value in enumerate(EVENTS_DU3['TIME']) if value in filter_set_DU3]
        indicies_DU3=list([index for index, value in events_3])
        TIMES_DU3=[value for index,value in events_3]
        
        W_MOM_DU3=np.array([W_MOM_DU3[i] for i in indicies_DU3])
        PI_DU3=np.array([PI_DU3[i] for i in indicies_DU3])
        q_3=np.array([q_3[i] for i in indicies_DU3])
        u_3=np.array([u_3[i] for i in indicies_DU3])
        print(u_3)
    
        TIMES_12=np.concatenate((TIMES_DU1,TIMES_DU2))

        #DU1 RESPONSE FILES
    
        PHI_DU12=np.concatenate((PHI_DU1,PHI_DU2))
    
    #MRF weighted
#    with fits.open(response_dir+'/mrf/ixpe_d1_20170101_alpha075_05.mrf') as hdu:
#        SPECRESP_MRF_DU1=hdu[1].data
#        Aeff_mu_E_DU1=SPECRESP_MRF_DU1['SPECRESP']
        #print(Aeff_mu_E_DU1[0][0])
        

    #MRF UNWEIGHTED
    with fits.open(response_dir+'/mrf/ixpe_d1_20170101_05.mrf') as hdu:
        SPECRESP_MRF_DU1=hdu[1].data
        Aeff_mu_E_DU1=SPECRESP_MRF_DU1['SPECRESP']
    #ARF
#    with fits.open(response_dir+'/arf/ixpe_d1_20170101_alpha075_05.arf') as hdu:
#        SPECRESP_ARF_DU1=hdu[1].data
#        Aeff_E_DU1=SPECRESP_ARF_DU1['SPECRESP']
        
#        ENERGY_LO=SPECRESP_MRF_DU1['ENERG_LO']
#        ENERGY_HI=SPECRESP_MRF_DU1['ENERG_HI']


    #ARF
    with fits.open(response_dir+'/arf/ixpe_d1_20170101_05.arf') as hdu:
        SPECRESP_ARF_DU1=hdu[1].data
        Aeff_E_DU1=SPECRESP_ARF_DU1['SPECRESP']
        
        #ENERGY_LO=SPECRESP_MRF_DU1['ENERG_LO']
        #ENERGY_HI=SPECRESP_MRF_DU1['ENERG_HI']
        
        
       
    
        #DU2 RESPONSE FILES
    
    #MRF
#    with fits.open(response_dir+'/mrf/ixpe_d2_20170101_alpha075_05.mrf') as hdu:
#        SPECRESP_MRF_DU2=hdu[1].data
#        Aeff_mu_E_DU2=SPECRESP_MRF_DU2['SPECRESP']

    
    #MRF
    with fits.open(response_dir+'/mrf/ixpe_d2_20170101_05.mrf') as hdu:
        SPECRESP_MRF_DU2=hdu[1].data
        Aeff_mu_E_DU2=SPECRESP_MRF_DU2['SPECRESP']
        
        
    #ARF
    with fits.open(response_dir+'/arf/ixpe_d2_20170101_05.arf') as hdu:
        SPECRESP_ARF_DU2=hdu[1].data
        Aeff_E_DU2=SPECRESP_ARF_DU2['SPECRESP']
        
        
        
            #DU3 RESPONSE FILES
    #MRF
    with fits.open(response_dir+'/mrf/ixpe_d3_20170101_05.mrf') as hdu:
        SPECRESP_MRF_DU3=hdu[1].data
        Aeff_mu_E_DU3=SPECRESP_MRF_DU3['SPECRESP']
    #ARF
    with fits.open(response_dir+'/arf/ixpe_d3_20170101_05.arf') as hdu:
        SPECRESP_ARF_DU3=hdu[1].data
        Aeff_E_DU3=SPECRESP_ARF_DU3['SPECRESP']
        
        

    #ENERGY_BINS=np.array( list( enumerate( tuple( zip(ENERGY_LO,ENERGY_HI) ),1 ))) 
       
        
    
    
    # Define the parameters
    phase_bin_number = phase_bin_num # Number of pulse phase bins
    phase_minimum = 0  # Minimum normalised phase
    phase_maximum = 1#2*np.pi#1  # Maximum normalised phase

    bspace = np.linspace((phase_minimum), (phase_maximum), phase_bin_number + 1)
    phase_bin_list = [(bspace[i - 1], bspace[i]) for i in range(1, len(bspace))]

    
    phase_plot=[np.mean(i) for i in phase_bin_list] #phase bin centers
    
    av_phase_err=[(i[1]-i[0])/2 for i  in phase_bin_list]
    #av_phase_err=[y/2 for y in av_mod_err]
    
    #calculating phase for each event for each DU

    v=v
    v_dot=v_dot
    v_double_dot=v_double_dot
    t_0=t_0#1.9393835*10**8
    


    def phase_v_double_dot(v,v_dot,v_double_dot,t,t_0):
    #print(v_dot)
        phi=( (v*(t-t_0)) + (1/2)*(v_dot)*(t-t_0)**2 + (1/6)*(v_double_dot)*(t-t_0)**3 )
        phi=phi%1
        return phi
    


    
    phase_DU1=phase_v_double_dot(v,v_dot,v_double_dot,np.array(TIMES_DU1),t_0)
    
    phase_DU2=phase_v_double_dot(v,v_dot,v_double_dot,np.array(TIMES_DU2),t_0)
    
    phase_DU3=phase_v_double_dot(v,v_dot,v_double_dot,np.array(TIMES_DU3),t_0)
    
    
    PD_array=[]
    dPD_array=[]
    
    PA_array=[]
    dPA_array=[]
    
    C_gamma_array=[]
    
    C_gamma_array_12=[]
    C_gamma_array_3=[]
    
    
    
    #phase_plot=[]
    
    for i in phase_bin_list:
        phase_min=i[0]
        phase_max=i[1]
        phase_midpoint=np.mean(i)
        
        
       
        # Selecting photons within phase bin range
        
        W_MOM_DU1_phase_cut=W_MOM_DU1[(phase_min<=phase_DU1) & (phase_DU1<=phase_max)]
        PI_DU1_phase_cut=PI_DU1[(phase_min<=phase_DU1) & (phase_DU1<=phase_max)]
        q_1_phase_cut=q_1[(phase_min<=phase_DU1) & (phase_DU1<=phase_max)]
        u_1_phase_cut=u_1[(phase_min<=phase_DU1) & (phase_DU1<=phase_max)]
                          
                        
        W_MOM_DU2_phase_cut=W_MOM_DU2[(phase_min<=phase_DU2) & (phase_DU2<=phase_max)]
        PI_DU2_phase_cut=PI_DU2[(phase_min<=phase_DU2) & (phase_DU2<=phase_max)]
        q_2_phase_cut=q_2[(phase_min<=phase_DU2) & (phase_DU2<=phase_max)]
        u_2_phase_cut=u_2[(phase_min<=phase_DU2) & (phase_DU2<=phase_max)]
                          
                          
        W_MOM_DU3_phase_cut=W_MOM_DU3[(phase_min<=phase_DU3) & (phase_DU3<=phase_max)]
        PI_DU3_phase_cut=PI_DU3[(phase_min<=phase_DU3) & (phase_DU3<=phase_max)]
        q_3_phase_cut=q_3[(phase_min<=phase_DU3) & (phase_DU3<=phase_max)]
        u_3_phase_cut=u_3[(phase_min<=phase_DU3) & (phase_DU3<=phase_max)]
        
        # Assigning response variables to each event   
        Aeff_mu_event_DU1=[Aeff_mu_E_DU1[i-1] for i in PI_DU1_phase_cut]   
        Aeff_mu_event_DU2=[Aeff_mu_E_DU2[i-1] for i in PI_DU2_phase_cut]
        Aeff_mu_event_DU3=[Aeff_mu_E_DU3[i-1] for i in PI_DU3_phase_cut]

        Aeff_event_DU1=[Aeff_E_DU1[i-1] for i in PI_DU1_phase_cut]
        Aeff_event_DU2=[Aeff_E_DU2[i-1] for i in PI_DU2_phase_cut]
        Aeff_event_DU3=[Aeff_E_DU3[i-1] for i in PI_DU3_phase_cut]
        
        # just mue for analytic cacl
        
        #mu_DU1=Aeff_mu_event_DU1/Aeff_event_DU1
        #mu_DU2=Aeff_mu_event_DU2/Aeff_event_DU2
        #mu_DU3=Aeff_mu_event_DU3/Aeff_event_DU3
        
        #Settign weighting to 0
        W_MOM_DU1_phase_cut=np.array(list([1]*len(Aeff_event_DU1)))
        W_MOM_DU2_phase_cut=np.array(list([1]*len(Aeff_event_DU2)))
        W_MOM_DU3_phase_cut=np.array(list([1]*len(Aeff_event_DU3)))
        
        #Calculating weighted Stokes
        #DU1
        I_NEFF_1_phase_cut=np.sum(W_MOM_DU1_phase_cut/Aeff_event_DU1)
        dI_NEFF_1_sqrd_phase_cut=np.sum( (W_MOM_DU1_phase_cut/Aeff_event_DU1)**2 ) 
            #DU2
        I_NEFF_2_phase_cut=np.sum(W_MOM_DU2_phase_cut/Aeff_event_DU2)
        dI_NEFF_2_sqrd_phase_cut=np.sum( (W_MOM_DU2_phase_cut/Aeff_event_DU2)**2 ) 
            #DU3
        I_NEFF_3_phase_cut=np.sum(W_MOM_DU3_phase_cut/Aeff_event_DU3)
        dI_NEFF_3_sqrd_phase_cut=np.sum( (W_MOM_DU3_phase_cut/Aeff_event_DU3)**2 ) 
            #TOT
        dI_NEFF_TOT_sqrd_phase_cut=dI_NEFF_1_sqrd_phase_cut+dI_NEFF_2_sqrd_phase_cut+dI_NEFF_3_sqrd_phase_cut
        dI_NEFF_TOT_phase_cut=np.sqrt(dI_NEFF_TOT_sqrd_phase_cut)
        I_NEFF_TOT_phase_cut=I_NEFF_1_phase_cut+I_NEFF_2_phase_cut+I_NEFF_3_phase_cut
        
        C_gamma_array.append(I_NEFF_TOT_phase_cut)

        C_gamma_array_12.append(I_NEFF_1_phase_cut+I_NEFF_2_phase_cut) #NEW TEST
        C_gamma_array_3.append(I_NEFF_3_phase_cut)

        # Stokes Q

            #DU1
        Q_NEFF_1_phase_cut=np.sum( (W_MOM_DU1_phase_cut*q_1_phase_cut) / Aeff_mu_event_DU1)
        dQ_NEFF_1_sqrd_phase_cut=np.sum( ( (W_MOM_DU1_phase_cut*q_1_phase_cut)/Aeff_event_DU1 )**2 )
            #DU2
        Q_NEFF_2_phase_cut=np.sum( (W_MOM_DU2_phase_cut*q_2_phase_cut) / Aeff_mu_event_DU2)
        dQ_NEFF_2_sqrd_phase_cut=np.sum( ( (W_MOM_DU2_phase_cut*q_2_phase_cut)/Aeff_event_DU2 )**2 )
            #DU3
        Q_NEFF_3_phase_cut=np.sum( (W_MOM_DU3_phase_cut*q_3_phase_cut) / Aeff_mu_event_DU3)
        dQ_NEFF_3_sqrd_phase_cut=np.sum( ( (W_MOM_DU3_phase_cut*q_3_phase_cut)/Aeff_event_DU3 )**2 )
            #TOT
            
        dQ_NEFF_TOT_sqrd_phase_cut=dQ_NEFF_1_sqrd_phase_cut+dQ_NEFF_2_sqrd_phase_cut+dQ_NEFF_3_sqrd_phase_cut
        dQ_NEFF_TOT_phase_cut=np.sqrt(dQ_NEFF_TOT_sqrd_phase_cut)
        
        
        Q_NEFF_TOT_phase_cut=Q_NEFF_1_phase_cut+Q_NEFF_2_phase_cut+Q_NEFF_3_phase_cut



       # Stokes U 
            #DU1
        U_NEFF_1_phase_cut=np.sum( (W_MOM_DU1_phase_cut*u_1_phase_cut) / Aeff_mu_event_DU1)
        dU_NEFF_1_sqrd_phase_cut=np.sum( ( (W_MOM_DU1_phase_cut*u_1_phase_cut)/Aeff_event_DU1 )**2 )
            #DU2
        U_NEFF_2_phase_cut=np.sum( (W_MOM_DU2_phase_cut*u_2_phase_cut) / Aeff_mu_event_DU2)
        dU_NEFF_2_sqrd_phase_cut=np.sum( ( (W_MOM_DU2_phase_cut*u_2_phase_cut)/Aeff_event_DU2 )**2 )
            #DU3
        U_NEFF_3_phase_cut=np.sum( (W_MOM_DU3_phase_cut*u_3_phase_cut) / Aeff_mu_event_DU3)
        dU_NEFF_3_sqrd_phase_cut=np.sum( ( (W_MOM_DU3_phase_cut*u_3_phase_cut)/Aeff_event_DU3 )**2 )
        
        #TOT
        dU_NEFF_TOT_sqrd_phase_cut=dU_NEFF_1_sqrd_phase_cut+dU_NEFF_2_sqrd_phase_cut+dU_NEFF_3_sqrd_phase_cut
        dU_NEFF_TOT_phase_cut=np.sqrt(dU_NEFF_TOT_sqrd_phase_cut)

        U_NEFF_TOT_phase_cut=U_NEFF_1_phase_cut+U_NEFF_2_phase_cut+U_NEFF_3_phase_cut


        q_phase_cut=Q_NEFF_TOT_phase_cut/I_NEFF_TOT_phase_cut
        u_phase_cut=U_NEFF_TOT_phase_cut/I_NEFF_TOT_phase_cut

        dq_phase_cut=dQ_NEFF_TOT_phase_cut/I_NEFF_TOT_phase_cut
        du_phase_cut=dU_NEFF_TOT_phase_cut/I_NEFF_TOT_phase_cut

        PD_phase_cut=np.sqrt( (q_phase_cut**2) + (u_phase_cut**2) )
        PD_array.append(PD_phase_cut)
        
        dPD_phase_cut=np.sqrt( (q_phase_cut*dq_phase_cut)**2 + (u_phase_cut*du_phase_cut)**2 )/PD_phase_cut
        dPD_array.append(dPD_phase_cut)


        PA_phase_cut=0.5*math.atan2(u_phase_cut,q_phase_cut)
        PA_array.append(PA_phase_cut)
        
        
        dPA_phase_cut=0.5*(np.sqrt( (u_phase_cut*dq_phase_cut)**2 + (q_phase_cut*du_phase_cut)**2)/ (PD_phase_cut**2))
        dPA_array.append(dPA_phase_cut)
        
        
        
        
    #Plotting total count rate over all mod angle bins as a function of phase
    plt.figure()
    plt.title('total cr wrt phase')
    plt.plot(phase_plot,C_gamma_array,'.')
    plt.ylabel('C(gamma)')
    plt.xlabel('gamma')
    plt.show()

    plt.figure()
    plt.plot(phase_plot,PD_array,'.')
    plt.ylabel('PD')
    plt.show()

    plt.figure()
    plt.plot(phase_plot,PA_array,'.')
    plt.ylabel('PA')
    plt.show()



    #Finding the fudge factor
    #Taking the fourier transform of I(gamma)

    I_FT=fft(C_gamma_array)
    n=len(C_gamma_array)
    fft_magnitude=np.abs(I_FT)/n
    print('fft magnitude',fft_magnitude)
    plt.figure()
    plt.xscale('log')
    plt.yscale('log')
    plt.plot(phase_plot,fft_magnitude)
    plt.show()

    T=1/v

    #Converting pulse phase to time for fourier products
    pulse_phase_time_convert=[pp*T for pp in phase_plot]

    
    #Analytic calc
    #Ref lightcurve
    #lc_ref=Lightcurve(phase_plot,C_gamma_array)

    lc_ref_3=Lightcurve(phase_plot,C_gamma_array_3)
    #lc_ref_3
    lc_ref_3_pf_convert=Lightcurve(pulse_phase_time_convert,C_gamma_array_3)
    lc_3=Lightcurve.make_lightcurve(EVENTS_DU3['TIME'],dt=1/64,gti=GTI_master)
    lc_12=Lightcurve.make_lightcurve(TIMES_12,dt=1/64,gti=GTI_master)

    avg_cs = AveragedCrossspectrum.from_lightcurve(lc_12,lc_3,16,norm='frac')
    av_power_norm_real=avg_cs.power.real[(fmin<=avg_cs.freq) & (avg_cs.freq<=fmax)].mean()

    norm_usual=(np.sqrt((fmax-fmin))/np.sqrt(av_power_norm_real))



    #plt.figure()
    #plt.plot(lc_ref_3.time,lc_ref_3.counts)
    #plt.show()
    #plt.figure()
    #plt.plot(lc_ref_3_2dec.time,lc_ref_3_2dec.counts)
    #plt.show()

    c_ft=fft(C_gamma_array)
    #c_ft_3=fft(C_gamma_array_3)
    
    ref_1_mag=np.abs(c_ft[0])
    #ref_1_mag_3=np.abs(c_ft_3[0])
    #print('ref 1 mag',ref_1_mag)
    norm=np.array(1/np.array(np.mean(C_gamma_array))*np.array(ref_1_mag))
    #print('norm',norm)
    #norm_3=np.array(1/np.array(np.mean(C_gamma_array_12))*np.array(ref_1_mag_3))
    #print('norm 3',norm_3)
    #norm_123=np.array(1/np.array(np.mean(C_gamma_array_12))*np.array(ref_1_mag))
    #print('norm 123',norm_123)

    PA_array=np.array(PA_array)
    PD_array=np.array(PD_array)

    mod_angle_bin_list=enumerate(mod_angle_bin_list,1)



    #cs_mean=[]
    #cs_pco_arr=[]
    cs_12_3_mean=[]
    cs_dc_12_arr=[]
    #I_ps_av_pf_convert_arr=[]
    I_ps_arr=[]
    for i in mod_angle_bin_list:

        mod_mid=np.mean(i[1])

        mod_min=i[1][0]
        mod_max=i[1][1]

        TIMES_12_BIN = TIMES_12[(mod_min <= PHI_DU12) & (PHI_DU12 <= mod_max)]
        
        lc_12_bin=Lightcurve.make_lightcurve(TIMES_12_BIN,dt=1/64,gti=GTI_master)

        #cs_Pco=AveragedCrossspectrum.from_lightcurve(lc_12_bin,lc_3,16,norm='frac')
        #cs_Pco_mean=cs_Pco.power[(fmin<=cs_Pco.freq) & (cs_Pco.freq<=fmax)].mean()
        #cs_pco_arr.append(cs_Pco_mean)
        #Analytic countrate according to modulation function
        #dc= np.array(C_gamma_array) * (mod_angle_bin_width/np.pi) * ( 1 + ( (0.3*PD_array) * (np.cos((2*PA_array)-(2*mod_mid))) ))
        #plt.figure()
        #plt.title('Pco')
        #plt.xscale('log')
        #plt.yscale('log')
        #plt.plot(cs_Pco.freq,cs_Pco.power,'.')
        #plt.show
        dc_12= np.array(C_gamma_array_12) * (mod_angle_bin_width/np.pi) * ( 1 + ( (0.3*PD_array) * (np.cos((2*PA_array)-(2*mod_mid))) ))



        I_lc_12=Lightcurve(phase_plot,dc_12)
        #dc_lc_12_phase_convert=Lightcurve(pulse_phase_time_convert,dc_12)
        #plt.figure()
        #plt.plot(I_lc_12.time,I_lc_12.counts)
        #plt.title('not converted')
        #plt.show()
        #lc_sub=Lightcurve(phase_plot,dc)
        I_lc=Lightcurve(phase_plot,C_gamma_array)
        I_lc_pf_convert=Lightcurve(pulse_phase_time_convert,C_gamma_array)

        
        #plt.figure()
        #plt.plot(dc_lc_12_phase_convert.time,dc_lc_12_phase_convert.counts)
        #plt.title('converted')
        #plt.show()
        
        
        I_ps=Powerspectrum.from_lightcurve(I_lc,norm='frac')
        #print('I_ps',I_ps.power)
        I_ps_av=I_ps.power.mean()
        I_ps_arr.append(I_ps_av)


        #I_ps_pf_convert=Powerspectrum.from_lightcurve(I_lc_pf_convert,norm='frac')
        #I_ps_av_pf_convert=I_ps_pf_convert.power[(fmin<=I_ps_pf_convert.freq) & (I_ps_pf_convert.freq<=fmax)].mean()
        #I_ps_av_pf_convert_arr.append(I_ps_av_pf_convert)


        #cs=Crossspectrum.from_lightcurve(lc_sub,lc_ref,norm='frac')
        #cs_mean.append(np.mean(cs.power))


        cs_12_3=Crossspectrum.from_lightcurve(I_lc_12,lc_ref_3,norm='frac')
        cs_12_3_mean.append(np.mean(cs_12_3.power))
        #print('cs 12 3 mean',np.mean(cs_12_3.power))

       # cs_dc_12_convert=Crossspectrum.from_lightcurve(dc_lc_12_phase_convert,lc_ref_3_pf_convert,norm='frac')
       # cs_dc_12_convert_mean=cs_dc_12_convert.power[(fmin<=cs_dc_12_convert.freq) & (cs_dc_12_convert.freq<=fmax)].mean()
        #print('cs dc 12 convert mean',cs_dc_12_convert_mean)
        #cs_dc_12_arr.append(cs_dc_12_convert_mean)


        #plt.figure()
        #plt.plot(cs_12_3.freq,cs_12_3.power,'.')
        #plt.title('not converted')
        #plt.xscale('log')
        #plt.axvline(x=fmin)
        #plt.axvline(x=fmax)
        #plt.yscale('log')
        #plt.show()

        #plt.figure()
        #plt.plot(cs_dc_12_convert.freq,cs_dc_12_convert.power,'.')
        #plt.title('converted')
        #plt.axvline(x=fmin)
        #plt.axvline(x=fmax)
        #plt.xscale('log')
        #plt.yscale('log')
        #plt.show()

        #print('cs power',cs.power)
        #print('cs freq',cs.freq)
        
        #print('cs mean',np.mean(cs.power))


    mod_G_2dec=[np.sqrt(i.real**2 + i.imag**2) for i in cs_dc_12_arr]
    rms_2dec=np.array(mod_G_2dec)*norm



    I_rms=[i*norm for i in I_ps_arr]
    #I_rms_pf_convert=[i*norm for i in I_ps_av_pf_convert_arr]

    #mod_G_pco=[np.sqrt(i.real**2 + i.imag**2) for i in cs_pco_arr]
    #rms_pco=np.array(mod_G_pco)*norm_usual
    #print('I rms ps convert',I_rms_pf_convert)
    
    mod_G_12_3=[np.sqrt(i.real**2 + i.imag**2) for i in cs_12_3_mean]
    rms_12_3=np.array(mod_G_12_3)*norm

    #modulus_G=[np.abs(g) for g in cs_mean]
    #print('modulus G',modulus_G)
    #rms=np.array(modulus_G)*norm 

   # print('modulius G',modulus_G)
   # print('mod g 123',mod_G_12_3)

    #print(rms)
    atan2_vec=np.vectorize(math.atan2)
    phase = [(atan2_vec(i.imag,i.real))/(2*np.pi) for i in cs_12_3_mean]

   # print('I_rms',I_rms)
    #print(rms)
    #print(phase)
   # print(norm)
    #print(norm_123)
    #root2_rms123=[np.sqrt(2)*i for i in rms_12_3]
    #root2_I_rms=[np.sqrt(2)*i for i in I_rms]
    plt.figure()
    plt.title('rms')
    #plt.plot(mod_angle_bin_midpoint,rms_2dec,'.',label='rms_2dec')
    plt.plot(mod_angle_bin_midpoint,rms_12_3,'o',label='rms123')
    #plt.plot(mod_angle_bin_midpoint,rms_pco,'.',label='rms_pco')
    #plt.plot(mod_angle_bin_midpoint,rms,'.',label='rms')
    #plt.plot(mod_angle_bin_midpoint,root2_rms123,'.',label='root2_rms123')
    #plt.plot(mod_angle_bin_midpoint,root2_I_rms,'.',label='root2_I_rms')
   # plt.plot(mod_angle_bin_midpoint,rms_123_new_norm,'.',label='rms_123_new_norm')
    #plt.plot(mod_angle_bin_midpoint,I_rms,'.',label='I_rms')
    #plt.plot(mod_angle_bin_midpoint,I_rms,'.',label='I_rms')
    #plt.plot(mod_angle_bin_midpoint,I_rms_pf_convert,'.',label='I_rms_pf_convert')
    plt.legend()
    plt.show()
    plt.figure()
    plt.title('phase')
    plt.plot(mod_angle_bin_midpoint,phase,'.')
    plt.show()
     
    #print('rms',rms)
    #print('phase',phase)
        
        
    #Converting phase bin PA/PD to degrees and percent  
        
    PA_array=[np.degrees(i) for i in PA_array]
    dPA_array=[np.degrees(i) for i in dPA_array]
        
    PD_array=[100*i for i in PD_array]
    dPD_array=[100*i for i in dPD_array]
        
    #plt.figure()
    #plt.plot(phase_plot,PA_array,'.',label='PA')
    #plt.errorbar(phase_plot,PA_array,yerr=dPA_array,ls='none')

    #plt.figure()
    #plt.plot(phase_plot,PD_array,'.',label='PD')
    
    #plt.errorbar(phase_plot,PD_array,yerr=dPD_array,ls='none')
    #plt.legend()
    #plt.show()
    
    #analytic_saveout=np.array([rms,phase])
    analytic_saveout=np.array(tuple(zip(phase_plot, av_phase_err, PD_array, dPD_array, PA_array, dPA_array,mod_angle_bin_midpoint,phase,rms_12_3)))
    np.savetxt(f'/home/c2032014/Analytic_calculation/{source_name}_analytic_calc.txt',analytic_saveout)

    
    return phase_plot, av_phase_err, PD_array, dPD_array, PA_array, dPA_array, mod_angle_bin_midpoint,phase,rms_12_3
#,rms_pco